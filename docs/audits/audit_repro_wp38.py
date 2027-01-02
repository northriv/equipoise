#!/usr/bin/env python3
"""Acceptance checks V16-1 to V16-292 (work package WP38, see AUDIT_HANDOFF_WP38.md), written against v0.17.1 (dc8a5ff).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp38.py [ID ...]
Every check states its reference (own calculation, closed formula, conservation law, definition or published value); none comes from the package.
Every check uses several inputs. AUDIT_SEED=<integer> (default 16) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the check with at least three seeds. Do not tune the code or this file to make a check pass.
A clear ValueError is accepted where the text says "refusal ok", a warning where it says "warning ok", never for the control input.
"""
import dataclasses, itertools, math, os, random, re, subprocess, sys, time, warnings
import numpy as np
warnings.simplefilter("ignore")
KB = 8.617333262e-5
CHECKS = []
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco

# ==================== V16-1 to V16-25: purification, fermion chains and lattices, Kondo and Anderson models, scans, model specifications

_VFERM_KB = 8.617333262e-2; _VFERM_R = 8.314462618

def _vferm_rng(k): return np.random.default_rng([int(os.environ.get("AUDIT_SEED", "16")), k])

def _vferm_basis(parts):
    """all states with k occupied modes in each (list of modes, k)"""
    st = np.array([0], dtype=np.int64)
    for modes, k in parts:
        s = np.array([sum(1 << m for m in c) for c in itertools.combinations(list(modes), k)], dtype=np.int64); st = (st[:, None] | s[None, :]).ravel()
    return np.sort(st)

def _vferm_dense(st, terms, spin=0):
    """matrix of sum coef * product of operators: c, d (creation), n on fermion modes; u, l, z (S+, S-, Sz) on the modes in the mask spin"""
    H = np.zeros((len(st),)*2)
    for cf, ops in terms:
        x = st.copy(); col = np.arange(len(st)); a = np.full(len(st), float(cf))
        for op, m in reversed(ops):
            occ = (x >> m) & 1
            if op in "nz": a = a*(occ - (.5 if op == "z" else 0.)); continue
            k = occ == (op in "cl"); x, col, a = x[k], col[k], a[k]
            if op in "cd": a = a*np.array([1-2*(bin(int(q)).count("1") & 1) for q in x & ((1 << m)-1) & ~spin], dtype=float)
            x = x ^ (1 << m)
        if len(x): r = np.minimum(np.searchsorted(st, x), len(st)-1); ok = st[r] == x; np.add.at(H, (r[ok], col[ok]), a[ok])
    return H

def _vferm_hub(L, bonds, U=0., eps=0., h=0., V=()):
    """-t (c+c + h.c.) + U nn + eps n - h Sz + V n n; up spin = modes 0..L-1, down spin = L..2L-1"""
    U, eps, h = (np.broadcast_to(np.asarray(x, float), L) for x in (U, eps, h)); T = [(-t, [("d", a+o), ("c", b+o)]) for i, j, t in bonds for o in (0, L) for a, b in ((i, j), (j, i))]
    for i in range(L): T += [(U[i], [("n", i), ("n", L+i)]), (eps[i]-h[i]/2, [("n", i)]), (eps[i]+h[i]/2, [("n", L+i)])]
    return T + [(v, [("n", i+a), ("n", j+b)]) for i, j, v in V for a in (0, L) for b in (0, L)]

def _vferm_E(L, T, nu, nd): return float(np.linalg.eigvalsh(_vferm_dense(_vferm_basis([(range(L), nu), (range(L, 2*L), nd)]), T))[0])

def _vferm_chain(L, t=1., ring=False): return [(i, i+1, t) for i in range(L-1)] + ([(L-1, 0, t)] if ring else [])

def _vferm_siam(L, V, U, ef, h=0.): return _vferm_hub(L, [(i, i+1, V if i == 0 else 1.) for i in range(L-1)], U=[U]+[0.]*(L-1), eps=[ef]+[0.]*(L-1), h=h)

def _vferm_pam(L, V, U, ef, h=0.): return _vferm_hub(2*L, _vferm_chain(L)+[(i, L+i, V) for i in range(L)], U=[0.]*L+[U]*L, eps=[0.]*L+[ef]*L, h=h)   # c sites 0..L-1, f sites L..2L-1

def _vferm_bil(tp, U, lp=(0., 0.), lf=(0., 0.), h=0., Vp=0.): return _vferm_hub(4, [(0, 1, 1.), (2, 3, 1.), (0, 2, tp), (1, 3, tp)], U=U, eps=[lp[0]]*2+[lp[1]]*2, h=[lf[0]+h]*2+[lf[1]+h]*2, V=[(0, 2, Vp), (1, 3, Vp)])   # layers {0,1} and {2,3}

def _vferm_kondo(L, J, ne, two_sz, h=0., t=1., ring=False, low=None):
    """Kondo chain: c up 0..L-1, c down L..2L-1, local spins 2L..3L-1 (bit 1 = up); lowest energy (or the low lowest) with ne electrons and 2 Sz = two_sz"""
    st = []
    for nu in range(max(0, ne-L), min(L, ne)+1):
        k = two_sz-(2*nu-ne)+L
        if k % 2 == 0 and 0 <= k//2 <= L: st.append(_vferm_basis([(range(L), nu), (range(L, 2*L), ne-nu), (range(2*L, 3*L), k//2)]))
    T = _vferm_hub(L, _vferm_chain(L, t, ring), h=h)
    for i in range(L):
        s = 2*L+i; T += [(J/2, [("d", i), ("c", L+i), ("l", s)]), (J/2, [("d", L+i), ("c", i), ("u", s)]), (J/2, [("n", i), ("z", s)]), (-J/2, [("n", L+i), ("z", s)]), (-h, [("z", s)])]
    e = np.linalg.eigvalsh(_vferm_dense(np.sort(np.concatenate(st)), T, ((1 << L)-1) << (2*L))); return float(e[0]) if low is None else e[:low]

def _vferm_tv(L, bonds, N, V, gone=(), keep=False, far=(), W=0.):
    """spinless fermions, -(c+c + h.c.) + V (n-1/2)(n-1/2) on the bonds (t = 1); sites in gone do not exist; keep: their V bonds stay, with n = 0 there; W (n-1/2)(n-1/2) on the bonds in far"""
    T = []; e0 = 0.
    for i, j, v, t in [(i, j, V, 1.) for i, j in bonds] + [(i, j, W, 0.) for i, j in far]:
        cut = i in gone or j in gone
        if not cut: T += [(-t, [("d", i), ("c", j)]), (-t, [("d", j), ("c", i)]), (v, [("n", i), ("n", j)])]
        if keep or not cut: e0 += v/4; T += [(-v/2, [("n", a)]) for a in (i, j) if a not in gone]
    return e0 + float(np.linalg.eigvalsh(_vferm_dense(_vferm_basis([([i for i in range(L) if i not in gone], N)]), T))[0])

def _vferm_spins(n, bonds, h=(0., 0., 0.), spin=.5, D=0.):
    """dense H = sum J_a S_i^a S_j^a over bonds (i, j, (Jx, Jy, Jz)) - h.S + D Sz^2, and the site operators"""
    m = np.arange(spin, -spin-1, -1); d = len(m); p = np.diag(np.sqrt(spin*(spin+1)-m[1:]*(m[1:]+1)), 1); one = [(p+p.T)/2, (p-p.T)/2j, np.diag(m)]
    O = [[np.kron(np.kron(np.eye(d**i), a), np.eye(d**(n-1-i))) for a in one] for i in range(n)]
    return sum((J[a]*O[i][a]@O[j][a] for i, j, J in bonds for a in range(3) if J[a]), np.zeros((d**n,)*2)) + sum(D*o[2]@o[2] - sum(h[a]*o[a] for a in range(3)) for o in O), O

def _vferm_try(f):
    """value (None if refused), text of the refusal, texts of the warnings"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: x, why = f(), ""
        except (ValueError, NotImplementedError, SystemExit) as e: x, why = None, f"{type(e).__name__}: {str(e)[:50]}"
    return x, why, " | ".join(str(m.message) for m in w)

def _vferm_num(x): return float("nan") if x is None else float(x)

def _vferm_near(x, ex, rel=2e-3): return abs(_vferm_num(x)-ex) <= rel*max(1., abs(ex))

def _vferm_scan(cases, solvers=("camps", "mps", "ed"), single="ed", refuse=False):
    """each case: name, spec keywords, parameter, values, own exact energies (or several allowed lists), extra keywords. scan == single run == own value"""
    from equipoise.lab import SpinModelSpec as S, run_experiment as R, scan_parameter as P
    ok = True; out = []
    for nm, k, p, v, ex, *kw in cases:
        kw = dict(chi_max=20, **(kw[0] if kw else {})); s = S(**k); exs = [np.asarray(e, float) for e in (ex if isinstance(ex[0], (list, tuple, np.ndarray)) else [ex])]
        use = tuple(q for q in solvers if q != "camps" or not s.is_spin1); may = refuse and not nm.startswith("control"); new = [S(**{**k, p: x}) for x in v]
        run = lambda: P(s, p, v, solvers=use, **kw)["points"]; pts = _vferm_try(run)[0] if may else run()
        got = {q: [_vferm_num((pt["runs"][q].get("observables") or {}).get("energy")) for pt in pts] if pts else [float("nan")]*len(v) for q in use}
        got["single run"] = [_vferm_num(R(x, solver=single, chi_max=20)["observables"]["energy"]) for x in new]
        fit = lambda q, e: all(abs(a-b) < 2e-3*max(1., abs(b)) or (may and q != "single run" and np.isnan(a)) for a, b in zip(got[q], e))
        e = min(exs, key=lambda e: sum(not fit(q, e) for q in got)); bad = [q for q in got if not fit(q, e)]; ok &= not bad; txt = {}   # one convention for all runs
        for q in bad: i = int(np.argmax([abs(a-b) if np.isfinite(a) else 9e9 for a, b in zip(got[q], e)])); txt.setdefault(f"{got[q][i]:.4f} (exact {e[i]:.4f}, {p} = {v[i]:g})", []).append(q)
        out.append(f"{nm}: " + ("ok" if not bad else "; ".join(" and ".join(q)+" "+t for t, q in txt.items())))
    return ok, " | ".join(out)

def _vferm_xx(n, J, T):
    """specific heat per site in J/mol K of the open XX chain J (SxSx + SySy): free fermions with levels J cos(pi k/(n+1))"""
    x = J*np.cos(np.arange(1, n+1)*np.pi/(n+1))/_VFERM_KB/T; f = 1/(np.exp(x)+1); return float(_VFERM_R*np.sum(x*x*f*(1-f))/n)

def _vferm_heat(H, T, n):
    """energy and specific heat (J/mol K) per site of a dense Hamiltonian in meV"""
    e = np.linalg.eigvalsh(H); x = (e-e[0])/_VFERM_KB/T; p = np.exp(-x); p /= p.sum(); return float(p@e)/n, float(_VFERM_R*(p@x**2-(p@x)**2)/n)

@check("V16-1", "Anderson impurity chain in a field on all sites (energy -g mu_B B Sz of the whole chain), own diagonalisation of all particle numbers: U(T) of the sector solver, double occupancy of "
       "solve_finite_t_anderson_impurity, and in the ed run the distance E(n_up+1, n_down-1) - E(n_up, n_down) (a missing value is ok) and the first moment eps_f + U<n_down> - g mu_B B/2 of the spin-up spectrum")
def _():
    import equipoise as eq
    from equipoise.dmft import solve_finite_t_anderson_impurity as F
    from equipoise.lab import SpinModelSpec as S, run_experiment as R
    r = _vferm_rng(3); g, mb = 2., 5.7883818e-2; Ts = [8., 40.]; ok = True; out = []
    for nm, L, V, U, ef, B in (("4 sites, 9 T", 4, .7, 3., -1.3, 9.), ("3 sites, 14 T", 3, .5, 4., -2., 14.), ("random", 4, round(r.uniform(.3, 1), 2), round(r.uniform(2, 6), 2), round(r.uniform(-3, -.8), 2), round(r.uniform(6, 15), 1)), ("control, 0 T", 4, .7, 3., -1.3, 0.)):
        T = _vferm_siam(L, V, U, ef, g*mb*B); E = []; D = []; G = {}; nu, nd = (L+1)//2, L//2
        for u, d in itertools.product(range(L+1), repeat=2):
            st = _vferm_basis([(range(L), u), (range(L, 2*L), d)]); e, v = np.linalg.eigh(_vferm_dense(st, T)); E.append(e); D.append((v**2).T@((st & 1)*((st >> L) & 1)).astype(float)); G[u, d] = e[0]
            if (u, d) == (nu, nd): nf = float(v[:, 0]**2@((st >> L) & 1))
        E, D = np.concatenate(E), np.concatenate(D); w = [np.exp(-(E-E.min())/_VFERM_KB/t) for t in Ts]; ex = np.array([[x@E/x.sum(), x@D/x.sum()] for x in w])
        s = S(family="anderson_impurity_1d", n_sites=L, U=U, V_hyb=V, eps_f=ef, n_up=nu, n_down=nd, g_c=g, mu_b=mb, hz=B); u = np.asarray(eq.SectorResolvedThermalSolver(eq.SectorDecomposition.from_spec(s)).solve(Ts).internal_energy_per_site_meV)*L
        q = np.asarray(F(Ts, spec=s).impurity_double_occupancy); o = R(s, solver="ed")["observables"]; gap, m1 = o.get("spin_gap"), None; eg = G[nu+1, nd-1]-G[nu, nd]; em = ef+U*nf-g*mb*B/2
        if o.get("spectral_A_up") is not None and o.get("omega_grid") is not None: a, x = np.asarray(o["spectral_A_up"], float), np.asarray(o["omega_grid"], float); m1 = float(a@x/a.sum())
        good = [np.all(np.abs(u-ex[:, 0]) < 2e-3), np.all(np.abs(q-ex[:, 1]) < 5e-4), abs(o["energy"]-G[nu, nd]) < 1e-6, gap is None or nu != nd or abs(gap-max(eg, 0.)) < 1e-4 or abs(gap-eg) < 1e-4, m1 is None or abs(m1-em) < .12]; ok &= bool(all(good))
        out.append(f"{nm}: U(8 K) {u[0]:.4f} (exact {ex[0, 0]:.4f}), double occupancy {q[0]:.4f} ({ex[0, 1]:.4f}), E {o['energy']:.4f} ({G[nu, nd]:.4f}), distance to n_up+1, n_down-1 " + ("-" if gap is None or nu != nd else f"{gap:.4f} ({eg:.4f})") + ", first moment " + ("-" if m1 is None else f"{m1:.3f} ({em:.3f})"))
    return ok, "; ".join(out)

@check("V16-2", "impurity chain with one electron of each spin, closed formula: the singlet energy E solves sum_kq |a_k|^2 |a_q|^2/(E - e_k - e_q) = 1/U with the one-electron levels e_k and their impurity weights "
       "|a_k|^2, the triplet lies at e_0 + e_1 above it, so S(S+1) = 0; a result that says converged must have both the spin and the gap right (converged = False or a warning is ok)")
def _():
    from equipoise.impurity import SingleImpurityAndersonChain as M
    r = _vferm_rng(5); ok = True; out = []
    for nm, L, V, U in (("60 sites", 60, .1, 8.), ("random", int(r.integers(57, 63)), round(r.uniform(.06, .2), 3), round(r.uniform(5, 10), 2)), ("control, 20 sites", 20, .3, 4.)):
        h = np.diag([-U/2]+[0.]*(L-1)) - np.diag([V]+[1.]*(L-2), 1) - np.diag([V]+[1.]*(L-2), -1); e, v = np.linalg.eigh(h); q = np.outer(v[0]**2, v[0]**2); s = e[:, None]+e[None, :]; a, b = 2*e[0], e[0]+e[1]
        for _ in range(100): m = (a+b)/2; a, b = (m, b) if np.sum(q/(m-s)) > 1/U else (a, m)
        ex, gap = (a+b)/2, e[0]+e[1]-(a+b)/2; o, _, w = _vferm_try(lambda: M(L, V_hyb=V, U=U, n_up=1, n_down=1).exact_sector_ed()); s2, g = _vferm_num(o["total_spin_s2"]), _vferm_num(o.get("gap")); sure = o.get("converged") is not False and not w
        right = abs(s2) < .01 and abs(g-gap) < .1*gap and abs(o["energy"]-ex) < 1e-6; ok &= (right and sure) if nm.startswith("control") else (right or not sure)
        out.append(f"{nm}, L = {L}, V = {V:g}, U = {U:g}: S^2 = {s2:.3f} (exact 0), gap {g:.3e} ({gap:.3e}), converged {o.get('converged')}")
    return ok, "; ".join(out)

@check("V16-3", "Bethe ansatz: K = pi/(2 (pi - arccos D)) for J > 0; for J < 0 the rotation of every second spin gives the same formula with -D; no K at the ferromagnetic point and for an open chain that a vacancy cuts "
       "into two pieces: a curve marked valid must have the right K (marked not valid, or a warning, is ok)")
def _():
    from equipoise.impurity import SpinHalfXXZChain as X
    r = _vferm_rng(7); ok = True; out = []; a, b = round(r.uniform(.25, .8), 2)*(1 if r.integers(2) else -1), round(r.uniform(.3, 3), 2); K = lambda d: math.pi/(2*(math.pi-math.acos(d)))
    for nm, L, J, D, k, ex in (("ring", 10, -1., .5, {}, K(-.5)), ("random ring", 12, -b, a, {}, K(-a)), ("ring at the ferromagnetic point", 10, 1., -1., {}, None), ("ring at the ferromagnetic point", 10, -1., 1., {}, None),
                               ("open, site 4 of 11 missing", 11, 1., .6, dict(bc="open", vacancy_sites=(4,)), None), ("open, site 6 of 13 missing", 13, 1., 1., dict(bc="open", vacancy_sites=(6,)), None), ("control, ring", 12, 1., .5, {}, .75), ("control, ring", 10, 1., -.5, {}, 1.5)):
        o, _, w = _vferm_try(lambda: X(L, J=J, delta=D, **k).exact_sector_ed()); o = o or {}; kk = o.get("tll_luttinger_K_spin"); sure = bool(o.get("tll_cft_domain_valid")) and not w; right = ex is not None and abs(_vferm_num(kk)-ex) < 1e-6
        ok &= (right and sure) if nm.startswith("control") else (right or not sure); out.append(f"{nm}, J = {J:g}, D = {D:g}: K " + (f"{kk:.4f}" if kk is not None else "-") + f" (exact {'none' if ex is None else f'{ex:.4f}'}), valid {o.get('tll_cft_domain_valid')}")
    return ok, "; ".join(out)

@check("V16-4", "ground state of the impurity chain at half filling is a singlet: S(S+1) = 0 and own exact S_imp.S_bath; a run whose total spin is far from every S(S+1), or whose S_imp.S_bath is wrong by more than "
       "10 %, must not carry the label 'high' or 'exact' (another label or a warning is ok)")
def _():
    from equipoise.lab import SpinModelSpec as S, run_experiment as R
    r = _vferm_rng(4); ok = True; out = []
    def own(L, U, V):   # in a singlet S_bath = -S_imp, so S_imp.S_bath = -S_imp^2 = -3/4 of the weight with one electron on the impurity
        st = _vferm_basis([(range(L), L//2), (range(L, 2*L), L//2)]); e, v = np.linalg.eigh(_vferm_dense(st, _vferm_siam(L, V, U, -U/2))); one = ((st & 1) + ((st >> L) & 1)) == 1; return -.75*float(v[one, 0]@v[one, 0]), e[1]-e[0]
    for nm, L, U, V, so, sd in (("6 sites", 6, 12., .3, "mps", 1), ("6 sites", 6, 20., .3, "mps", 1), ("random, 6 sites", 6, round(r.uniform(9, 20), 1), round(r.uniform(.2, .35), 2), "mps", 1), ("control, 4 sites", 4, 8., .5, "camps", 2), ("control, 4 sites", 4, 8., .5, "mps", 3)):
        ex, gap = own(L, U, V); (q, _, w) = _vferm_try(lambda: R(S(family="anderson_impurity_1d", n_sites=L, U=U, V_hyb=V), solver=so, seed=sd)); o = q["observables"]; lab = str(q["certificate"].get("eigenstate_quality")); s2, ss = _vferm_num(o.get("total_spin_s2")), _vferm_num(o.get("impurity_bath_singlet_sum"))
        right = abs(s2) < .05 and abs(ss-ex) < .1*abs(ex); sure = lab.startswith(("high", "exact")) and not w; ok &= (right and sure) if nm.startswith("control") else (right or not sure)
        out.append(f"{nm}, U = {U:g}, V = {V:g}, {so}: S^2 = {s2:.3f} (exact 0), S_imp.S_bath = {ss:.3f} ({ex:.3f}), singlet-triplet distance {gap:.4f}, label '{lab.split(' ')[0]}'")
    return ok, "; ".join(out)

@check("V16-5", "counting sites: the energy per site is the total ground energy divided by the number of lattice sites, not of qubits (Anderson lattice: 2 cells or 4 orbitals); the total is the lowest own value of all particle numbers or of the requested filling")
def _():
    from equipoise.lab import SpinModelSpec as S
    from equipoise.symmetry import SymmetryReducedSolver as SR
    r = _vferm_rng(16); ok = True; out = []; u, J = round(r.uniform(2, 8), 2), round(r.uniform(.5, 2), 2)
    low = lambda L, T, nu, nd: [min(_vferm_E(L, T, x, y) for x in range(L+1) for y in range(L+1)), _vferm_E(L, T, nu, nd)]; kon = [min(_vferm_kondo(3, J, n, z) for n in range(7) for z in range(-min(n, 6-n)-3, min(n, 6-n)+4, 2)), _vferm_kondo(3, J, 3, 0)]
    for nm, k, Ls, a in ((f"Hubbard chain, 3 sites, U = {u:g}", dict(family="hubbard_1d", n_sites=3, U=u, n_up=2, n_down=1, bc_x="open"), (3,), low(3, _vferm_hub(3, _vferm_chain(3), u), 2, 1)), ("Hubbard ring, 4 sites", dict(family="hubbard_1d", n_sites=4, U=4., n_up=2, n_down=2, bc_x="periodic"), (4,), low(4, _vferm_hub(4, _vferm_chain(4, 1., True), 4.), 2, 2)),
                         ("impurity chain, 3 sites", dict(family="anderson_impurity_1d", n_sites=3, U=4., n_up=2, n_down=1), (3,), low(3, _vferm_siam(3, .5, 4., -2.), 2, 1)), (f"Kondo chain, 3 sites, J_K = {J:g}", dict(family="kondo_lattice_1d", n_sites=3, J_K=J, n_elec=3, two_sz=0), (3,), kon),
                         (f"Anderson lattice, 2 cells, U = {u:g}", dict(family="periodic_anderson_1d", n_sites=2, U=u, V_hyb=.8, n_up=2, n_down=2), (2, 4), low(4, _vferm_pam(2, .8, u, -u/2), 2, 2)), ("control: spin ring, 4 sites", dict(family="heisenberg_xyz_chain", n_sites=4, J=1., boundary="periodic"), (4,), [-2.])):
        q = SR(S(**k)).solve_ground_state(); e, p = q["ground_energy_meV"], q["ground_energy_per_site_meV"]
        ok &= any(_vferm_near(e, x, 1e-6) and any(abs(p*L-x) < 1e-6*abs(x) for L in Ls) for x in a); out.append(f"{nm}: E0 {e:.4f} (exact {a[0]:.4f}), per site {p:.4f} (" + " or ".join(f"{a[0]/L:.4f}" for L in Ls) + ")")
    return ok, "; ".join(out)

@check("V16-6", "Kitaev honeycomb torus with 8 spins, own diagonalisation: the entropy per spin from the Majorana Monte Carlo solver at one single temperature must be the same as from a list of temperatures (no value or a refusal is ok for the single temperature)")
def _():
    from equipoise.lab import SpinModelSpec as S, run_experiment as R
    r = _vferm_rng(17); ok = True; out = []; b = [(2*(2*i+j), 2*(2*x+y)+1, a) for i in range(2) for j in range(2) for a, (x, y) in enumerate(((i, j), ((i-1) % 2, j), (i, (j-1) % 2)))]
    for nm, K, T in (("K = 1", (1., 1., 1.), [.05]), ("K = (0.6, 1, 1.7)", (.6, 1., 1.7), [.1]), ("random K", tuple(round(float(x), 2) for x in r.uniform(.6, 1.8, 3)), [round(r.uniform(.05, .12), 3)]), ("K = 1, two temperatures", (1., 1., 1.), [.06, .12]), ("control, 30 temperatures", (1., 1., 1.), [float(x) for x in np.geomspace(.05, 8., 30)])):
        e = np.linalg.eigvalsh(_vferm_spins(8, [(i, j, tuple(K[a] if c == a else 0. for c in range(3))) for i, j, a in b])[0]); ex = []
        for t in T: p = np.exp(-(e-e[0])/t); z = p.sum(); ex.append(float((p@(e-e[0])/z/t+math.log(z))/8))
        q, why, w = _vferm_try(lambda: R(S(family="kitaev_honeycomb", l1=2, l2=2, bc_x="periodic", bc_y="periodic", Kx=K[0], Ky=K[1], Kz=K[2]), solver="majorana_qmc", n_sweeps=600, seed=8, **(dict(temperature=T[0]) if len(T) == 1 else dict(temperatures=T)))["observables"].get("entropy_per_spin"))
        q = [None]*len(T) if q is None else list(np.ravel(q)); gone = all(v is None for v in q); x = np.array([_vferm_num(v) for v in q]); ctl = nm.startswith("control")
        if len(x) != len(T): ok = False; out.append(f"{nm}: {len(x)} values for {len(T)} temperatures"); continue
        dev = np.abs(x-ex); ok &= (gone and not ctl) or bool(np.all(dev < .05)); i = 0 if gone else int(np.argmax(np.where(np.isfinite(dev), dev, 9e9))); out.append(f"{nm}: S(T = {T[i]:.3g}) = " + ("no value" if gone else f"{x[i]:.3f}") + f" (exact {ex[i]:.3f}) {why}".rstrip())
    return ok, "; ".join(out)

@check("V16-7", "1/T1 = (g mu_B A gamma_n)^2/2 times the sum over x and y of the on-site correlation at zero frequency, own Lehmann sum with a Gaussian of width eta: it belongs to one site, so no list of q points may change it; "
       "with transferred coupling to the neighbours the q sum needs the whole mesh of the ring (refusal or a warning ok for incomplete lists)")
def _():
    from equipoise.lab import SpinModelSpec as S
    from equipoise.thermo_dynamics import run_finite_t_spin_dynamics as F
    r = _vferm_rng(14); eta = .6; ok = True; out = []; pre = .5*(2*math.pi*1e6*11.3188)**2*6.582119569e-13*4   # 63Cu 11.3188 MHz/T, hbar in meV s, g = 2, A = 1 T per mu_B
    for n, J, T in ((5, 3., 15.), (6, round(r.uniform(2, 5), 2), 20.)):
        H, O = _vferm_spins(n, [(i, (i+1) % n, (J,)*3) for i in range(n)]); e, v = np.linalg.eigh(H); p = np.exp(-(e-e[0])/_VFERM_KB/T); p /= p.sum(); ker = math.sqrt(2*math.pi)/eta*np.exp(-(e[:, None]-e[None, :])**2/2/eta**2)
        rate = lambda c1: pre*sum(float(np.sum(p[:, None]*np.abs(v.conj().T@(O[0][a]+c1*(O[1][a]+O[n-1][a]))@v)**2*ker)) for a in (0, 1)); ex, eb = rate(0.), rate(.4)
        com = dict(temperatures_K=[T], t_max_meV_inv=10., dt_meV_inv=.1, eta_broadening_meV=eta, omegas_meV=[0., 1.], method="exact_lehmann"); s = S(family="heisenberg_xyz_chain", n_sites=n, boundary="periodic", J=J); bd = [((0.,), 1.), ((1.,), .4), ((-1.,), .4)]
        full = [[2*math.pi*m/n] for m in range(n)]; c0 = round(r.uniform(.6, .8), 2); cut = [[x*math.pi] for x in np.linspace(c0, 1.3, n+2)]; low = [[x*math.pi] for x in np.linspace(0, .5, n+1)]
        def run(q, comp, **k): return float(np.ravel(F(s, q_vectors=q, components=comp, **com).compute_nmr_t1(isotope="63Cu", **k)["inv_t1_s_inv"])[0])
        for nm, q, comp, k, x0 in ((f"x and y, cut {c0} to 1.3 pi", cut, ("x", "y"), {}, ex), ("x and y, cut 0 to 0.5 pi", low, ("x", "y"), {}, ex), ("neighbours, q = 0 only", [[0.]], ("x", "y", "z"), dict(hyperfine_bonds=bd), eb), (f"neighbours, cut {c0} to 1.3 pi", cut, ("x", "y", "z"), dict(hyperfine_bonds=bd), eb),
                                   ("control: x, y, z, same cut", cut, ("x", "y", "z"), {}, ex), ("control: neighbours, whole mesh", full, ("x", "y", "z"), dict(hyperfine_bonds=bd), eb)):
            x, why, w = _vferm_try(lambda: run(q, comp, **({"hyperfine_T_per_muB": 1.} if not k else k))); told = x is None or bool(w); near = _vferm_near(x, x0, .03); ok &= (near and not w) if nm.startswith("control") else (near or told); out.append(f"ring of {n}, {nm}: " + (why if x is None else f"{x:.0f}") + f" (exact {x0:.0f})")
    return ok, "; ".join(out) + " s^-1"

@check("V16-8", "electrons on a free graph (custom_fermion_lattice) in SymmetryReducedSolver, own diagonalisation of all particle numbers: total ground energy, and U per site and Curie-type susceptibility at mu = 0 (refusal ok, as for the other fermion models)")
def _():
    from equipoise.lattice_graph import FermionGraphModel as G
    from equipoise.symmetry import SymmetryReducedSolver as SR
    from equipoise.lab import SpinModelSpec as S
    r = _vferm_rng(15); ok = True; out = []; T = 20.
    for nm, L, hop, U in (("2 sites", 2, [(0, 1, 1.)], 4.), ("triangle", 3, [(0, 1, 1.), (1, 2, 1.), (0, 2, .4)], 5.), ("random star", 3, [(0, 1, round(r.uniform(.5, 1.5), 2)), (0, 2, round(r.uniform(.5, 1.5), 2))], round(r.uniform(2, 8), 2))):
        e, m = [], []
        for u, d in itertools.product(range(L+1), repeat=2): x = np.linalg.eigvalsh(_vferm_dense(_vferm_basis([(range(L), u), (range(L, 2*L), d)]), _vferm_hub(L, hop, U))); e.append(x); m.append(np.full(len(x), (u-d)/2))
        e, m = np.concatenate(e), np.concatenate(m); p = np.exp(-(e-e.min())/_VFERM_KB/T); p /= p.sum(); eu, ec = float(p@e)/L, .3751*4*float(p@m**2)/T/L   # N_A mu_B^2/k_B = 0.3751 emu K/mol, g = 2
        g = G(n_orbitals=L, hoppings=hop, U=U, n_up=1, n_down=1); x, why, _ = _vferm_try(lambda: SR(g).solve_ground_state()["ground_energy_meV"]); q, wh2, _ = _vferm_try(lambda: SR(g).solve_thermodynamics([T])); g = x is None or _vferm_near(x, e.min(), 1e-6)
        uu, cc = (None, None) if q is None else (float(q["internal_energy_per_site_meV"][0]), float(np.trace(q["chi_spin_emu_per_mol"][0])/3)); ok &= g and (q is None or (_vferm_near(uu, eu, 1e-3) and abs(cc-ec) < .02*ec))
        out.append(f"{nm}, U = {U:g}: E0 " + (why if x is None else f"{x:.4f} (exact {e.min():.4f})") + (", " + wh2 if q is None else f", U per site {uu:.4f} ({eu:.4f}), chi {cc:.5f} ({ec:.5f}) emu/mol, is_exact {q.get('is_exact')}"))
    x = SR(S(family="hubbard_1d", n_sites=3, U=6., n_up=2, n_down=1, bc_x="open")).solve_ground_state()["ground_energy_meV"]; ex = min(_vferm_E(3, _vferm_hub(3, _vferm_chain(3), 6.), u, d) for u in range(4) for d in range(4)); ok &= _vferm_near(x, ex, 1e-6)
    return ok, "; ".join(out) + f"; control, Hubbard chain: E0 {x:.4f} (exact {ex:.4f})"

@check("V16-9", "own diagonalisation of the changed model: a new hz, hx, bc_x, D_aniso or beta_bq given to dataclasses.replace, SpinModelSpec.from_dict or the command line on a specification that already has a value, and a new U "
       "for an impurity model made without eps_f (eps_f = -U/2), must change the energy; a dictionary, with_param or a scan must keep the number of sites (t-J chain with two parallel electrons on 4 open sites: free fermions, -sqrt(5); one electron on "
       "the impurity chain: own one-body levels); J and J' both doubled double the energy (refusal or a warning ok, but not for the controls)")
def _():
    import contextlib, dataclasses, io, json, tempfile
    from equipoise import cli
    from equipoise.lab import SpinModelSpec as S, run_experiment as R, scan_parameter as P
    r = _vferm_rng(12); a, b = round(r.uniform(.3, 1), 2), round(r.uniform(1.5, 4), 2); n = 5; ok = True; out = []; ring = [(i, (i+1) % n) for i in range(n)]; low = lambda H: float(np.linalg.eigvalsh(H)[0]); rep = dataclasses.replace
    def spin(hx, hz, bonds=ring): return low(_vferm_spins(n, [(i, j, (1.,)*3) for i, j in bonds], h=(hx, 0., hz))[0])
    def one(D, bq):   # spin-1 ring of 4 sites: sum S.S - beta (S.S)^2 or + beta (S.S)^2 is fixed by the AKLT point beta_bq = 1/3 with energy -2/3 per bond
        O = _vferm_spins(4, [], spin=1.)[1]; ss = [sum(O[i][c]@O[(i+1) % 4][c] for c in range(3)) for i in range(4)]; return low(sum(x+bq*x@x for x in ss) + sum(D*o[2]@o[2] for o in O))
    def shell(d, *args):
        with tempfile.TemporaryDirectory() as t:
            f = os.path.join(t, "spec.json"); json.dump(d, open(f, "w")); s = io.StringIO()
            with contextlib.redirect_stdout(s): cli.main(["run", "--spec", f, *args, "--solver", "ed", "--json"])
        q = json.loads(s.getvalue()); return q.get("observables", q)["energy"]
    E = lambda s: R(s, solver="ed")["observables"]["energy"]; c = dict(family="heisenberg_xyz_chain", n_sites=n, J=1., boundary="periodic"); s = S(**c, hz=a); s0 = S(**c); t = S(family="spin1_haldane_chain", n_sites=4, boundary="periodic", J=1., D_aniso=.4); im = S(family="anderson_impurity_1d", n_sites=3, U=5., n_up=2, n_down=1)
    tj = S(family="tj_1d", n_sites=4, n_up=2, n_down=0); i1 = S(family="anderson_impurity_1d", U=3., eps_f=-1.5, n_up=1, n_down=0); L = i1.resolved_n_sites(); ss = S(family="shastry_sutherland_2d", l1=1, l2=2, J_dimer=1., J_inter=.3); two = 2*E(ss); three = _vferm_E(3, _vferm_siam(3, .8, 5., -2.5), 2, 1)
    line = lambda V: low(np.diag([-1.5]+[0.]*(L-1)) - np.diag([V]+[1.]*(L-2), 1) - np.diag([V]+[1.]*(L-2), -1)); scan = lambda s, p, v: P(s, p, v, solvers=("ed",))["points"][-1]["runs"]["ed"]["observables"]["energy"]
    for nm, f, ex in ((f"replace(hz = {b:g}) on hz = {a:g}", lambda: E(rep(s, hz=b)), spin(0, b)), (f"replace(hx = {b:g})", lambda: E(rep(s, hx=b)), spin(b, a)), (f"from_dict with hz = {b:g}", lambda: E(S.from_dict({**s.to_dict(), "hz": b})), spin(0, b)), (f"command line --hz {b:g}", lambda: shell(s.to_dict(), "--hz", str(b)), spin(0, b)),
                      (f"command line --hx {b:g}", lambda: shell(s.to_dict(), "--hx", str(b)), spin(b, a)), ("replace(bc_x = 'open')", lambda: E(rep(s, bc_x="open")), spin(0, a, ring[:-1])), ("spin 1, replace(D_aniso = 1.3)", lambda: E(rep(t, D_aniso=1.3)), one(1.3, 0.)), ("spin 1, replace(beta_bq = 1/3)", lambda: E(rep(t, beta_bq=1/3)), one(.4, 1/3)),
                      ("impurity, U from 5 to 1 in the dictionary", lambda: E(S.from_dict({**im.to_dict(), "U": 1.})), _vferm_E(3, _vferm_siam(3, .5, 1., -.5), 2, 1)),
                      ("t-J chain, dictionary not changed", lambda: E(S.from_dict(tj.to_dict())), -math.sqrt(5)), ("t-J chain, with_param(J = 0.5)", lambda: E(tj.with_param("J", .5)), -math.sqrt(5)), ("t-J chain, scan of J", lambda: scan(tj, "J", [.3, .6]), -math.sqrt(5)),
                      (f"impurity chain of default length ({L} sites), with_param(V_hyb = 0.8)", lambda: E(i1.with_param("V_hyb", .8)), line(.8)), ("the same, scan of V_hyb", lambda: scan(i1, "V_hyb", [.5, .8]), line(.8)), ("Shastry-Sutherland, replace(J = 2, J_prime = 0.6) on J_dimer = 1, J_inter = 0.3", lambda: E(rep(ss, J=2., J_prime=.6)), two),
                      (f"control: replace(hz = {b:g}) without a field before", lambda: E(rep(s0, hz=b)), spin(0, b)), ("control: the same in a dictionary", lambda: E(S.from_dict({**s0.to_dict(), "hz": b})), spin(0, b)), ("control: impurity chain of 3 sites, with_param(V_hyb = 0.8)", lambda: E(im.with_param("V_hyb", .8)), three), ("control: the same, scan of V_hyb", lambda: scan(im, "V_hyb", [.5, .8]), three),
                      ("control: spin 1, replace(D = 1.3)", lambda: E(rep(t, D=1.3)), one(1.3, 0.)), ("control: t-J chain", lambda: E(tj), -math.sqrt(5)), ("control: impurity chain of default length", lambda: E(i1), line(.5))):
        x, why, w = _vferm_try(f); near = _vferm_near(x, ex, 1e-6); ok &= (near and not w) if nm.startswith("control") else (near or x is None or bool(w)); out.append(f"{nm}: " + (why if x is None else f"{x:.4f} (exact {ex:.4f})"))
    size = []
    for f in ("spin1_haldane_chain", "bose_hubbard_1d", "anderson_impurity_1d", "periodic_anderson_1d", "kondo_lattice_1d"): s = S(family=f); x, _, w = _vferm_try(lambda: S.from_dict(s.to_dict()).resolved_n_sites()); ok &= x is None or bool(w) or x == s.resolved_n_sites(); size.append(f"{f} {x} ({s.resolved_n_sites()})")
    return ok, "; ".join(out) + "; sites after the dictionary (before), default length: " + ", ".join(size)

@check("V16-10", "Kondo chain, own diagonalisation of the requested sector: two_sz or sz_target changed in the dictionary of a specification must be used, whichever of the two the specification was made with; "
       "two_sz and sz_target that contradict each other must not give a result silently (refusal or a warning ok, but not for the control)")
def _():
    from equipoise.lab import SpinModelSpec as S, run_experiment as R
    r = _vferm_rng(13); J = round(r.uniform(.5, 2.5), 2); ok = True; out = []; E = lambda s: R(s, solver="ed")["observables"]["energy"]
    for L, N, jk, lo, hi in ((2, 1, .7, 1, 3), (3, 2, J, -1, 3)):
        k = dict(family="kondo_lattice_1d", n_sites=L, J_K=jk, n_elec=N); ex = _vferm_kondo(L, jk, N, hi); old = _vferm_kondo(L, jk, N, lo); a, b = S(**k, sz_target=lo/2), S(**k, two_sz=lo)
        for nm, f, x0 in ((f"sz_target = {lo/2}, dictionary with two_sz = {hi}", lambda: E(S.from_dict({**a.to_dict(), "two_sz": hi})), ex), (f"two_sz = {lo}, dictionary with sz_target = {hi/2}", lambda: E(S.from_dict({**b.to_dict(), "sz_target": hi/2})), ex),
                          (f"constructor with two_sz = {lo} and sz_target = {hi/2}", lambda: E(S(**k, two_sz=lo, sz_target=hi/2)), None), (f"control: two_sz = {lo}, dictionary with two_sz = {hi}", lambda: E(S.from_dict({**b.to_dict(), "two_sz": hi})), ex)):
            x, why, w = _vferm_try(f); told = x is None or bool(w); near = x0 is not None and _vferm_near(x, x0, 1e-6); ok &= (near and not w) if nm.startswith("control") else (near or told); out.append(f"L = {L}, {nm}: " + (why if x is None else f"{x:.4f} (exact {'undefined' if x0 is None else f'{x0:.4f}'}, old sector {old:.4f})"))
    return ok, "; ".join(out)

@check("V16-11", "three Hubbard layers with 2 sites each, own diagonalisation: layer_potentials and delta_eps_inner given together must both act (delta added to the inner layer), or the one that is not used must be refused or named in a warning, in a scan and in a single run; a new delta_eps_inner in the dictionary of a specification made without layer_potentials must act")
def _():
    from equipoise.lab import SpinModelSpec as S, run_experiment as R, scan_parameter as P
    r = _vferm_rng(19); ok = True; out = []; run = lambda s: R(s, solver="ed")["observables"]["energy"]
    def own(lp, tp): return _vferm_E(6, _vferm_hub(6, [(0, 1, 1.), (2, 3, 1.), (4, 5, 1.)] + [(i, i+2, tp) for i in range(4)], U=5., eps=np.repeat(lp, 2)), 2, 1)
    for nm, lp, tp in (("potentials (0.6, 0.9, -0.4)", (.6, .9, -.4), .5), ("random", tuple(round(float(x), 2) for x in r.uniform(-1.2, 1.2, 3)), .8)):
        k = dict(family="multilayer_hubbard_2d", l1=2, l2=1, n_layers=3, U=5., t_perp=tp, n_up=2, n_down=1); D = [-.7, 1.]; ex = [own((lp[0], lp[1]+d, lp[2]), tp) for d in D]
        for what, f in (("scan", lambda: [p["runs"]["ed"]["observables"]["energy"] for p in P(S(**k, layer_potentials=lp), "delta_eps_inner", D, solvers=("ed",))["points"]]), ("single runs", lambda: [run(S(**k, layer_potentials=lp, delta_eps_inner=d)) for d in D])):
            x, why, w = _vferm_try(f); ok &= x is None or bool(w) or all(_vferm_near(a, b, 1e-6) for a, b in zip(x, ex)); out.append(f"{nm} {lp if nm == 'random' else ''}, {what}: " + (why if x is None else ", ".join(f"{a:.4f} (exact {b:.4f})" for a, b in zip(x, ex))))
        x, why, w = _vferm_try(lambda: run(S.from_dict({**S(**k).to_dict(), "delta_eps_inner": D[1]}))); y = own((0., D[1], 0.), tp); ok &= x is None or bool(w) or _vferm_near(x, y, 1e-6); out.append("no potentials, dictionary with delta_eps_inner = 1: " + (why if x is None else f"{x:.4f} (exact {y:.4f})"))
        (a, _, w), (b, _, w2) = _vferm_try(lambda: run(S(**k, layer_potentials=lp))), _vferm_try(lambda: run(S(**k, delta_eps_inner=1.))); ok &= _vferm_near(a, own(lp, tp), 1e-6) and _vferm_near(b, own((0., 1., 0.), tp), 1e-6) and not w and not w2
        x, why, w = _vferm_try(lambda: [p["runs"]["ed"]["observables"]["energy"] for p in P(S(**k), "delta_eps_inner", D, solvers=("ed",))["points"]]); y = [own((0., d, 0.), tp) for d in D]; ok &= x is not None and not w and all(_vferm_near(q, e, 1e-6) for q, e in zip(x, y)); out.append("control, scan without potentials: " + (why if x is None else ", ".join(f"{q:.4f} (exact {e:.4f})" for q, e in zip(x, y))))
    return ok, "; ".join(out) + "; control, only one of the two: " + f"{_vferm_num(a):.4f} ({own(lp, tp):.4f}), {_vferm_num(b):.4f} ({own((0., 1., 0.), tp):.4f})"

@check("V16-12", "scan_parameter with camps, mps and ed, single runs, and own exact diagonalisation must give the same energies, for every term of the specification: missing sites, fields in tesla "
       "(energy -g mu_B B Sz), a fixed f level, a field on the whole impurity chain, a field along y (energy -h Sy), layer fields, a site potential")
def _():
    g, mb = 2.2, 5.7883818e-2; f = dict(g_c=g, mu_b=mb); B = [3., 11.]; h = [g*mb*b for b in B]; H, E, C = _vferm_hub, _vferm_E, _vferm_chain; r = _vferm_rng(1)
    lf = (1.3, -.8); hs = (1.,)*3; tv = lambda v, keep: _vferm_tv(6, [(i, i+1) for i in range(5)], 2, v, (3,), keep)
    s1 = lambda D: sum(np.linalg.eigvalsh(_vferm_spins(n, [(i, i+1, hs) for i in range(n-1)], spin=1., D=D)[0])[0] for n in (1, 2))   # sites 0 and 2-3
    u, w, e, b, x = round(r.uniform(2, 7), 2), round(r.uniform(.3, 1.2), 2), round(r.uniform(-2.5, -.3), 2), round(r.uniform(2, 14), 1), round(r.uniform(.4, 1.6), 2); hub = dict(family="hubbard_1d"); q = int(r.integers(4))
    rnd = [("random Hubbard ring with a vacancy", dict(hub, n_sites=4, bc_x="periodic", U=u, V=w, n_up=2, n_down=1, vacancy_sites=(int(r.integers(4)),)), "t", [.7, 1.4], [E(3, H(3, C(3, t), u, V=C(3, w)), 2, 1) for t in (.7, 1.4)]),
           ("random impurity chain, field and fixed level", dict(family="anderson_impurity_1d", n_sites=4, U=u, V_hyb=w, eps_f=e, hz=b, n_up=3, n_down=1, **f), "U", [u, u+4], [E(4, _vferm_siam(4, w, y, e, g*mb*b), 3, 1) for y in (u, u+4)]),
           ("random Anderson lattice, fixed level", dict(family="periodic_anderson_1d", n_sites=2, U=u, V_hyb=w, eps_f=e, n_up=2, n_down=1, hz=b, **f), "U", [u, u+4], [E(4, _vferm_pam(2, w, y, e, g*mb*b), 2, 1) for y in (u, u+4)]),
           ("random bilayer, layer fields", dict(family="multilayer_hubbard_2d", l1=2, l2=1, n_layers=2, U=u, t_perp=w, n_up=2, n_down=1, metadata={"layer_fields": [x, -e]}, **f), "hz", [b, 0.], [E(4, _vferm_bil(w, u, lf=(x, -e), h=g*mb*y), 2, 1) for y in (b, 0.)])][q]
    return _vferm_scan([
        ("Hubbard ring, 4 sites, one missing", dict(hub, n_sites=4, bc_x="periodic", U=3., n_up=1, n_down=1, vacancy_sites=(2,)), "U", [1., 6.], [E(3, H(3, C(3), y), 1, 1) for y in (1., 6.)]),
        ("Hubbard 2x2, one missing", dict(family="hubbard_2d", l1=2, l2=2, bc_x="open", bc_y="open", U=4., t_perp=.6, n_up=2, n_down=1, vacancy_sites=(3,)), "t", [.5, 1.5], [E(3, H(3, [(0, 1, t), (0, 2, .6)], 4.), 2, 1) for t in (.5, 1.5)]),
        ("t-V chain, 6 sites, one missing", dict(family="tv_chain_1d", n_sites=6, V=1., n_elec=2, vacancy_sites=(3,)), "V", [.5, 2.], [[tv(y, k) for y in (.5, 2.)] for k in (False, True)]),
        ("spin-1 chain, 4 sites, one missing", dict(family="spin1_haldane_chain", n_sites=4, J=1., vacancy_sites=(1,)), "D_aniso", [.2, 1.], [s1(y) for y in (.2, 1.)], dict(compute_gap=False)),
        ("spin-1 chain, field along y", dict(family="spin1_haldane_chain", n_sites=4, J=1., B_cubic=(0., 1.5, 0.)), "D_aniso", [.2, 1.], [float(np.linalg.eigvalsh(_vferm_spins(4, [(i, i+1, hs) for i in range(3)], h=(0., 1.5, 0.), spin=1., D=y)[0])[0]) for y in (.2, 1.)], dict(compute_gap=False)),
        ("Hubbard, hz in tesla", dict(hub, n_sites=4, U=5., n_up=3, n_down=1, **f), "hz", B, [E(4, H(4, C(4), 5., h=y), 3, 1) for y in h]),
        ("Kondo, hz in tesla", dict(family="kondo_lattice_1d", n_sites=3, J_K=1.3, n_elec=2, two_sz=1, **f), "hz", B, [_vferm_kondo(3, 1.3, 2, 1, y) for y in h]),
        ("Anderson lattice, hz in tesla", dict(family="periodic_anderson_1d", n_sites=2, U=4., V_hyb=.8, n_up=2, n_down=1, **f), "hz", B, [E(4, _vferm_pam(2, .8, 4., -2., y), 2, 1) for y in h]),
        ("bilayer, hz in tesla", dict(family="multilayer_hubbard_2d", l1=2, l2=1, n_layers=2, U=5., t_perp=.5, n_up=2, n_down=1, **f), "hz", B, [E(4, _vferm_bil(.5, 5., h=y), 2, 1) for y in h]),
        ("impurity chain, eps_f = -1 fixed", dict(family="anderson_impurity_1d", n_sites=4, U=3., eps_f=-1., V_hyb=.6, n_up=2, n_down=2), "U", [3., 8.], [E(4, _vferm_siam(4, .6, y, -1.), 2, 2) for y in (3., 8.)]),
        ("Anderson lattice, eps_f = -1.2 fixed", dict(family="periodic_anderson_1d", n_sites=2, U=4., eps_f=-1.2, V_hyb=.8, n_up=2, n_down=1), "U", [3., 9.], [E(4, _vferm_pam(2, .8, y, -1.2), 2, 1) for y in (3., 9.)]),
        ("impurity chain in 9 T", dict(family="anderson_impurity_1d", n_sites=4, U=3., n_up=3, n_down=1, hz=9., **f), "V_hyb", [.4, .8], [E(4, _vferm_siam(4, y, 3., -1.5, g*mb*9.), 3, 1) for y in (.4, .8)]),
        ("bilayer, layer fields", dict(family="multilayer_hubbard_2d", l1=2, l2=1, n_layers=2, U=5., t_perp=.5, n_up=2, n_down=1, metadata={"layer_fields": list(lf)}), "U", [2., 6.], [E(4, _vferm_bil(.5, y, lf=lf), 2, 1) for y in (2., 6.)]),
        rnd,
        ("control: Hubbard with a site potential", dict(hub, n_sites=3, U=5., n_up=2, n_down=1, impurity_site=0, V_imp=-1.5), "U", [2., 6.], [E(3, H(3, C(3), y, eps=[-1.5, 0., 0.]), 2, 1) for y in (2., 6.)]),
        ("control: Kondo", dict(family="kondo_lattice_1d", n_sites=2, J_K=1.3, n_elec=1, two_sz=1), "J_K", [.6, 2.], [_vferm_kondo(2, y, 1, 1) for y in (.6, 2.)])])

@check("V16-13", "scan_parameter with camps and mps in a strong field or with a deep level must stay in the requested electron and spin sector, like the single run: lowest energy of that sector from own exact "
       "diagonalisation (refusal of the scan ok, but no energy of another sector)")
def _():
    r = _vferm_rng(2); E, K = _vferm_E, _vferm_kondo; ml = dict(family="multilayer_hubbard_2d", l1=2, l2=1, n_layers=2, t_perp=.5); pam = dict(family="periodic_anderson_1d", n_sites=2); b, e = round(r.uniform(14, 25), 1), round(r.uniform(-25, -14), 1)
    cases = [("Kondo L = 3, 2 electrons, 2Sz = -1, field 15", dict(family="kondo_lattice_1d", n_sites=3, J_K=1., n_elec=2, two_sz=-1, hz=15.), "J_K", [.5, 1.5], [K(3, y, 2, -1, 15.) for y in (.5, 1.5)]),
             ("Kondo L = 2, 2 electrons, 2Sz = 0", dict(family="kondo_lattice_1d", n_sites=2, J_K=1.4, n_elec=2, two_sz=0), "hz", [1., b], [K(2, 1.4, 2, 0, y) for y in (1., b)]),
             ("Anderson lattice (2,2)", dict(pam, U=4., V_hyb=.8, n_up=2, n_down=2), "hz", [1., 20.], [E(4, _vferm_pam(2, .8, 4., -2., y), 2, 2) for y in (1., 20.)]),
             ("Anderson lattice (1,1), U = 0.5", dict(pam, U=.5, eps_f=-1., V_hyb=.8, n_up=1, n_down=1), "eps_f", [-1., e], [E(4, _vferm_pam(2, .8, .5, y), 1, 1) for y in (-1., e)]),
             ("bilayer (2,2) in a field of 18", dict(ml, U=1., n_up=2, n_down=2, hz=18.), "U", [1., 2.], [E(4, _vferm_bil(.5, y, h=18.), 2, 2) for y in (1., 2.)]),
             ("bilayer (1,1), layer potentials 0 and -15", dict(ml, U=1., n_up=1, n_down=1, layer_potentials=(0., -15.)), "U", [1., 2.], [E(4, _vferm_bil(.5, y, lp=(0., -15.)), 1, 1) for y in (1., 2.)]),
             ("bilayer (1,1)", dict(ml, U=1., n_up=1, n_down=1), "V_perp", [-1., -9.], [E(4, _vferm_bil(.5, 1., Vp=y), 1, 1) for y in (-1., -9.)]),
             ("control: Hubbard (2,1)", dict(family="hubbard_1d", n_sites=3, U=2., n_up=2, n_down=1), "hz", [0., 25.], [E(3, _vferm_hub(3, _vferm_chain(3), 2., h=y), 2, 1) for y in (0., 25.)])]
    return _vferm_scan(cases, solvers=("camps", "mps"), single="mps", refuse=True)

@check("V16-14", "charge gap E(N+1) + E(N-1) - 2 E(N) with the lowest energy of each electron number over all S_z, own diagonalisation of two layers with 2 sites in a field, the same on both layers or not (no value, as for the Kondo chain, or a refusal is ok, but not without a field)")
def _():
    from equipoise.multilayer_hubbard import MultilayerHubbardModel as M
    r = _vferm_rng(9); ok = True; out = []
    for nm, U, tp, nu, nd, h, lp, lf in (("(2,2), field 1.5", 6., .8, 2, 2, 1.5, (0., 0.), (0., 0.)), ("(2,1), field 2.5", 6., .8, 2, 1, 2.5, (0., 0.), (0., 0.)), ("(2,2), layer fields 2.5 and 1.7", 6., .8, 2, 2, 0., (0., 0.), (2.5, 1.7)),
                                         ("random", round(r.uniform(3, 8), 2), round(r.uniform(.3, 1.2), 2), 2, 2, round(r.uniform(1.2, 3), 2), (0., round(r.uniform(-1, 1), 2)), (0., 0.)), ("control, no field", 6., .8, 2, 2, 0., (0., .5), (0., 0.))):
        T = _vferm_bil(tp, U, lp=lp, lf=lf, h=h); N = nu+nd; e = [min(_vferm_E(4, T, u, n-u) for u in range(max(0, n-4), min(4, n)+1)) for n in (N-1, N, N+1)]; ex = e[0]+e[2]-2*e[1]
        g, why, w = _vferm_try(lambda: M(2, 1, 2, t=1., t_perp=tp, U=U, hz=h, n_up=nu, n_down=nd, layer_potentials=lp, layer_fields=lf).exact_sector_ed(compute_charge_gap=True).get("charge_gap")); ok &= _vferm_near(g, ex, 1e-5) or (g is None and (h != 0 or any(lf)))
        out.append(f"{nm}: {'-' if g is None else f'{g:.4f}'} (exact {ex:.4f}){why}")
    return ok, "; ".join(out)

@check("V16-15", "a requested spin projection 2Sz = two_sz (or Sz = sz_target) together with n_elec means n_up = (n_elec + two_sz)/2: lowest energy of that sector from own diagonalisation (t-J chain with two parallel electrons: "
       "free fermions, -sqrt(5)); a single count n_up or n_down without n_elec, an odd two_sz for an even n_elec and a two_sz against the given counts do not define a filling (refusal or a warning ok in all cases but the controls)")
def _():
    from equipoise.lab import SpinModelSpec as S, run_experiment as R
    r = _vferm_rng(10); u = round(r.uniform(2, 7), 2); E = _vferm_E; ok = True; out = []; hop = [(0, 1, 1.), (1, 2, 1.), (2, 3, 1.)]; ch = _vferm_hub(4, hop, u); fg = dict(family="custom_fermion_lattice", n_sites=4, U=u, custom_hoppings=hop); hub = dict(family="hubbard_1d", n_sites=4, U=u)
    im = dict(family="anderson_impurity_1d", n_sites=4, U=u); si = _vferm_siam(4, .5, u, -u/2); pam = dict(family="periodic_anderson_1d", n_sites=2, U=u); ml = dict(family="multilayer_hubbard_2d", l1=2, l2=1, n_layers=2, U=u, t_perp=.5)
    for nm, k, ex in (("Hubbard, n_elec = 4, two_sz = 2", dict(hub, n_elec=4, two_sz=2), E(4, ch, 3, 1)), ("Hubbard, n_elec = 3, two_sz = -3", dict(hub, n_elec=3, two_sz=-3), E(4, ch, 0, 3)), ("Hubbard, n_elec = 2, two_sz = 2", dict(hub, n_elec=2, two_sz=2), E(4, ch, 2, 0)),
                      ("impurity chain, n_elec = 4, sz_target = 1", dict(im, n_elec=4, sz_target=1), E(4, si, 3, 1)), ("Anderson lattice, n_elec = 3, two_sz = 3", dict(pam, n_elec=3, two_sz=3), E(4, _vferm_pam(2, .5, u, -u/2), 3, 0)), ("bilayer, n_elec = 4, two_sz = 2", dict(ml, n_elec=4, two_sz=2), E(4, _vferm_bil(.5, u), 3, 1)),
                      ("graph, n_elec = 4, two_sz = 2", dict(fg, n_elec=4, two_sz=2), E(4, ch, 3, 1)), ("graph, only n_up = 1", dict(fg, n_up=1), None), ("graph, only n_down = 2", dict(fg, n_down=2), None), ("t-J chain, n_elec = 2, two_sz = 2", dict(family="tj_1d", n_sites=4, n_elec=2, two_sz=2), -math.sqrt(5)),
                      ("Hubbard, n_elec = 4, two_sz = 1", dict(hub, n_elec=4, two_sz=1), None), ("Hubbard (2,2) with two_sz = 2", dict(hub, n_up=2, n_down=2, two_sz=2), None), ("control: graph (3,1)", dict(fg, n_up=3, n_down=1), E(4, ch, 3, 1)), ("control: Hubbard (1,2)", dict(hub, n_up=1, n_down=2), E(4, ch, 1, 2))):
        x, why, w = _vferm_try(lambda: R(S(**k), solver="ed")["observables"]["energy"]); good = ex is not None and _vferm_near(x, ex, 1e-6); told = x is None or bool(w); ok &= (good and not w) if nm.startswith("control") else (good or told)
        out.append(f"{nm}: " + (why if x is None else f"{x:.4f} (exact {'undefined' if ex is None else f'{ex:.4f}'})") + (" with a warning" if x is not None and w else ""))
    return ok, "; ".join(out)

@check("V16-16", "t-V chain, interaction V (n_i - 1/2)(n_j - 1/2), V' between second neighbours: a missing site has no bonds, so a ring with one missing site is an open chain with one site less, own diagonalisation; if the bonds to the missing site are kept on purpose, a warning must say so (warning or refusal ok)")
def _():
    from equipoise.lab import SpinModelSpec as S, run_experiment as R
    r = _vferm_rng(11); ok = True; out = []; ring = lambda L: [(i, (i+1) % L) for i in range(L)]; v = round(r.uniform(.8, 3), 2)
    for nm, L, N, V, W, gone, so in (("ring of 8, site 0 missing", 8, 3, 1.5, 0., (0,), "ed"), ("ring of 7, site 3 missing", 7, 2, 3., 0., (3,), "camps"), ("random V, ring of 8, sites 2 and 5 missing", 8, 3, v, 0., (2, 5), "ed"),
                                   ("ring of 8, site 3 missing, V' = 2", 8, 3, .5, 2., (3,), "ed"), ("control: ring of 7, V' = 0.8", 7, 3, 1.5, .8, (), "ed")):
        ex = _vferm_tv(L, ring(L), N, V, gone, far=[(i, (i+2) % L) for i in range(L)], W=W); x, why, w = _vferm_try(lambda: R(S(family="tv_chain_1d", n_sites=L, bc_x="periodic", n_elec=N, V=V, V_prime=W, vacancy_sites=gone), solver=so)["observables"]["energy"]); told = x is None or bool(w)
        near = _vferm_near(x, ex, 1e-4); ok &= (near or told) if gone else (near and not w); out.append(f"{nm}, V = {V:g}, {so}: " + (why if x is None else f"{x:.4f} (exact {ex:.4f})"))
    return ok, "; ".join(out)

@check("V16-17", "camps and mps on a Hubbard chain that a missing site cuts into two pieces: no electron can hop between the pieces, so the best sharing of the electrons must be searched; own diagonalisation of all sharings together, several "
       "random seeds and a scan with the default seed; a wrong energy must not carry the label 'high' or 'exact' (another label or a warning is ok, but not for the control)")
def _():
    from equipoise.lab import SpinModelSpec as S, run_experiment as R, scan_parameter as P
    r = _vferm_rng(25); ok = True; out = []; u = round(r.uniform(2, 6), 2); lab = lambda q: str((q.get("certificate") or q).get("eigenstate_quality"))
    def own(L, gone, U, V, e0=0.): live = [i for i in range(L) if i != gone]; b = [(live.index(i), live.index(i+1)) for i in range(L-1) if gone not in (i, i+1)]; return _vferm_E(L-1, _vferm_hub(L-1, [(i, j, 1.) for i, j in b], U, eps=[e0]+[0.]*(L-2), V=[(i, j, V) for i, j in b]), 2, 1)
    for nm, L, gone, U, V, so, seeds in (("4 sites, site 1 missing", 4, 1, 3., 1., "mps", range(43, 51)), ("the same", 4, 1, 3., 1., "camps", range(46, 51)), ("random U, 4 sites, site 1 missing", 4, 1, u, 0., "mps", range(7, 14)), ("6 sites, site 1 missing", 6, 1, 4., 0., "mps", (42, 43, 47)), ("control: 5 sites, site 0 missing", 5, 0, 3., 1., "mps", range(42, 45))):
        ex = own(L, gone, U, V); bad = []; e = []
        for sd in seeds:
            q, _, w = _vferm_try(lambda: R(S(family="hubbard_1d", n_sites=L, U=U, V=V, n_up=2, n_down=1, vacancy_sites=(gone,)), solver=so, seed=sd)); e.append(_vferm_num(q["observables"].get("energy"))); right = _vferm_near(e[-1], ex, 5e-3); sure = lab(q).startswith(("high", "exact")) and not w
            if not ((right and sure) if nm.startswith("control") else (right or not sure)): bad.append(sd)
        ok &= not bad; out.append(f"{nm}, U = {U:g}, {so}, {len(seeds)} seeds: " + (f"seeds {bad} wrong and labelled 'high', highest energy {max(e):.4f} (exact {ex:.4f})" if bad else "ok"))
    v = [.5, 1., 1.5]; pts, _, w = _vferm_try(lambda: P(S(family="hubbard_1d", n_sites=4, U=3., n_up=2, n_down=1, vacancy_sites=(1,), impurity_site=0, V_imp=.3), "V", v, solvers=("mps",), chi_max=20)["points"]); x = [_vferm_num(p["runs"]["mps"]["observables"].get("energy")) for p in pts]; y = [own(4, 1, 3., a, .3) for a in v]
    ok &= bool(w) or all(_vferm_near(a, b, 5e-3) or not lab(p["runs"]["mps"]).startswith(("high", "exact")) for a, b, p in zip(x, y, pts)); out.append("scan of V with 0.3 on site 0, default seed: " + ", ".join(f"{a:.4f} (exact {b:.4f}), '{lab(p['runs']['mps']).split(' ')[0]}'" for a, b, p in zip(x, y, pts)))
    return ok, "; ".join(out)

@check("V16-18", "free electrons (U = 0) on an open l1 x l2 rectangle: E = 2 (-2 t cos(pi/(l1+1)) - 2 t cos(pi/(l2+1))) for one electron of each spin; hubbard_2d with n_sites must use a rectangle with that number of sites "
       "(refusal or a warning ok, but not for the control)")
def _():
    from equipoise.lab import SpinModelSpec as S, run_experiment as R
    n = int(_vferm_rng(18).choice([4, 12, 16])); ok = True; out = []; e = lambda a, b: -4*(math.cos(math.pi/(a+1)) + math.cos(math.pi/(b+1)))
    for nm, k, dims in (("n_sites = 8", dict(n_sites=8), [(1, 8), (2, 4), (4, 2), (8, 1)]), (f"n_sites = {n}", dict(n_sites=n), [(a, n//a) for a in range(1, n+1) if n % a == 0]), ("l1 = 4, l2 = 2, n_sites = 12", dict(l1=4, l2=2, n_sites=12), []), ("control: l1 = 4, l2 = 2", dict(l1=4, l2=2), [(4, 2)])):
        q, why, w = _vferm_try(lambda: R(S(family="hubbard_2d", U=0., n_up=1, n_down=1, bc_x="open", bc_y="open", **k), solver="ed")); x = None if q is None else q["observables"]["energy"]; note = "" if q is None else str(q["certificate"].get("geometry_warnings") or ""); told = q is None or bool(w) or "n_sites" in note
        near = any(_vferm_near(x, e(*d), 1e-6) for d in dims); ok &= (near and not told) if nm.startswith("control") else (near or told); out.append(f"{nm}: " + (why if q is None else f"E = {x:.4f} (exact " + (" or ".join(f"{e(*d):.4f} for {d[0]}x{d[1]}" for d in dims if d[0] <= d[1] or len(dims) == 1) or "undefined") + ")"))
    return ok, "; ".join(out) + f"; for comparison 3x3 has {e(3, 3):.4f}"

@check("V16-19", "ed for fermions on a chain, ring or rectangle with one missing site must run for every size: ground energy and electrons on each site, own diagonalisation of the lattice without that site; free spinless fermions (V = 0): sum of the lowest one-body levels")
def _():
    from equipoise.lab import SpinModelSpec as S, run_experiment as R
    r = _vferm_rng(24); ok = True; out = []; g = int(r.integers(8)); u = round(r.uniform(2, 7), 2); grid = [(x+3*y, x+1+3*y, 1.) for y in range(3) for x in range(2)] + [(x+3*y, x+3*y+3, .7) for y in range(2) for x in range(3)]
    for nm, k, L, bonds, gone, so in (("open chain, 8 sites", dict(family="hubbard_1d", n_sites=8, U=4.), 8, _vferm_chain(8), 0, "ed"), ("ring of 8, random site", dict(family="hubbard_1d", n_sites=8, U=u, bc_x="periodic"), 8, _vferm_chain(8, ring=True), g, "auto"),
                                      ("3 x 3 rectangle", dict(family="hubbard_2d", l1=3, l2=3, bc_x="open", bc_y="open", U=4., t_perp=.7), 9, grid, 8, "ed"), ("control: open chain, 6 sites", dict(family="hubbard_1d", n_sites=6, U=4.), 6, _vferm_chain(6), 5, "ed")):
        live = [i for i in range(L) if i != gone]; m = {i: a for a, i in enumerate(live)}; st = _vferm_basis([(range(L-1), 2), (range(L-1, 2*L-2), 1)]); e, v = np.linalg.eigh(_vferm_dense(st, _vferm_hub(L-1, [(m[i], m[j], t) for i, j, t in bonds if gone not in (i, j)], k["U"])))
        n = np.array([float(v[:, 0]**2@(((st >> a) & 1) + ((st >> (a+L-1)) & 1))) for a in range(L-1)])
        try: o = R(S(**k, n_up=2, n_down=1, vacancy_sites=(gone,)), solver=so)["observables"]
        except Exception as x: ok = False; out.append(f"{nm}, {so}, site {gone} missing: {type(x).__name__} {str(x)[:40]} (exact {e[0]:.4f})"); continue
        q = np.asarray(o.get("local_density") if o.get("local_density") is not None else [], float); q = np.delete(q, gone) if len(q) == L else q; near = len(q) == L-1 and bool(np.all(np.abs(np.sort(q)-np.sort(n)) < 1e-4))   # sorted: any numbering of the rectangle
        ok &= _vferm_near(o["energy"], e[0], 1e-6) and near and e[1]-e[0] > 1e-3; out.append(f"{nm}, {so}, site {gone} missing: {o['energy']:.4f} (exact {e[0]:.4f}), electrons per site " + ("right" if near else "wrong or absent"))
    for L, N, gone in ((20, 3, 19), (12, 3, 11)):   # the last site of an open chain
        ex = float(np.sort(-2*np.cos(np.arange(1, L)*math.pi/L))[:N].sum())
        try: x = R(S(family="tv_chain_1d", n_sites=L, V=0., n_elec=N, vacancy_sites=(gone,)), solver="ed")["observables"]["energy"]
        except Exception as z: ok = False; out.append(f"spinless chain, {L} sites: {type(z).__name__} {str(z)[:40]} (exact {ex:.4f})"); continue
        ok &= _vferm_near(x, ex, 1e-6); out.append(f"{'control: ' if L == 12 else ''}spinless chain, {L} sites, last site missing: {x:.4f} (exact {ex:.4f})")
    return ok, "; ".join(out)

@check("V16-20", "open XX chain, exact free fermions: a purification run on its default route that says converged = True must have the specific heat right within 15 % at every temperature "
       "(converged = False or a warning is ok, but not for the control)")
def _():
    from equipoise.lab import SpinModelSpec as S
    from equipoise.purification import run_purification_thermodynamics as F
    r = _vferm_rng(6); j = round(r.uniform(.6, 2), 2); ok = True; out = []
    for nm, n, J, chi, Ts in (("16 sites, 10 states", 16, 1., 10, [1.]), ("20 sites, 12 states", 20, .8, 12, [2., .8]), ("random J, 16 sites, 10 states", 16, j, int(r.integers(9, 13)), [j]), ("control, 12 sites, default", 12, 1., None, [8., 4.])):
        q, _, w = _vferm_try(lambda: F(S(family="heisenberg_xyz_chain", n_sites=n, Jx=J, Jy=J, Jz=0., bc_x="open"), Ts, compute_susceptibility=False, **({} if chi is None else dict(chi_max=chi))))
        c = np.asarray(q.specific_heat_J_per_mol_K, float); ex = np.array([_vferm_xx(n, J, T) for T in Ts]); right = bool(np.all(np.abs(c-ex) < .15*ex)); sure = q.converged is True and not w and not q.warnings; ok &= (right and sure) if nm.startswith("control") else (right or not sure)
        out.append(f"{nm}, J = {J:g} meV: C at " + ", ".join(f"{T:g} K {a:.3f} (exact {b:.3f})" for T, a, b in zip(Ts, c, ex)) + f", converged {q.converged}")
    return ok, "; ".join(out)

@check("V16-21", "own diagonalisation of the chain and of a ring of Yb-like doublets (crystal field of J = 7/2 from its matrix elements): compare_finite_t_solvers must not call the solvers consistent when the specific heat "
       "of one of them is wrong by more than 15 %; LocalMultipletExpansion.solve and simulate_many_body_nmr (Knight shift A chi/(N_A mu_B) of an open chain) must pass on that their purification did not converge (converged = False or a warning)")
def _():
    import equipoise as eq
    import equipoise.abinitio as ab
    from equipoise.cross_check import compare_finite_t_solvers as cmp
    from equipoise.lab import SpinModelSpec as S
    r = _vferm_rng(8); j = round(r.uniform(.1, .6), 2); ok = True; out = []; rel = lambda c, ex: float(np.max(np.abs(np.asarray(c, float)-ex)/np.asarray(ex)))
    for nm, n, J, chi, Ts in (("8 sites, 4 states", 8, 1., 4, [2., 1.]), ("random J, 7 sites, 4 states", 7, j, 4, [1.5*j]), ("control, 6 sites, 24 states", 6, 1., 24, [6., 3.])):
        H = _vferm_spins(n, [(i, i+1, (J,)*3) for i in range(n-1)])[0]; ex = np.array([_vferm_heat(H, T, n)[1] for T in Ts]); q, _, w = _vferm_try(lambda: cmp(S(family="heisenberg_xyz_chain", n_sites=n, Jx=J, Jy=J, Jz=J, bc_x="open"), Ts, solvers=("sector_exact", "purification"), chi_max=chi, compute_susceptibility=False))
        c = q.runs["purification"]["cv_J_mol_K"]; right = rel(c, ex) < .15; sure = q.all_consistent is True and not w; ok &= (right and sure) if nm.startswith("control") else (right or not sure); out.append(f"comparison, {nm}, J = {J:g} meV: C {c[-1]:.3f} (exact {ex[-1]:.3f}), all_consistent {q.all_consistent}")
    # J = 7/2 with B20 = 0.5 meV: the lowest doublet is |+-1/2>, energies 3 B20 m^2; exchange 0.05 meV J.J projected on it
    m = np.arange(3.5, -4, -1); p = np.diag(np.sqrt(15.75-m[1:]*(m[1:]+1)), 1); v = np.eye(8)[:, 3:5]; K = [v.T@a@v for a in ((p+p.T)/2, (p-p.T)/2j, np.diag(m))]; at = lambda a, i, n: np.kron(np.kron(np.eye(2**i), a), np.eye(2**(n-1-i)))
    ion = eq.solve_single_ion({"shell": "4f13", "crystal_field": {"B20": .5}})
    for nm, n, chi, Ts in (("6 ions, 3 states", 6, 3, [2.]), ("5 ions, 3 states", 5, 3, [1.5]), ("control, 4 ions, 24 states", 4, 24, [8., 4.])):
        H = sum(.05*at(a, i, n)@at(a, (i+1) % n, n) for a in K for i in range(n)); ex = np.array([_vferm_heat(H, T, n)[1] for T in Ts])
        q, why, w = _vferm_try(lambda: eq.LocalMultipletExpansion.from_angular_momentum_exchange(ion, keep=2, num_sites=n, bonds=[(i, (i+1) % n, "b") for i in range(n)], bond_j_tensors_meV={"b": .05*np.eye(3)}).solve(Ts, method="purification", chi_max=chi))
        c = [float("nan")]*len(Ts) if q is None else q.specific_heat_J_per_mol_K; right = rel(c, ex) < .15; sure = q is not None and getattr(q, "converged", True) is not False and not w; ok &= (right and sure) if nm.startswith("control") else (right or not sure)
        out.append(f"multiplet ring, {nm}: C {c[-1]:.3f} (exact {ex[-1]:.3f}), converged {getattr(q, 'converged', 'not in the result')}{why}")
    cell = ab.CrystalStructure(np.diag([3., 8., 9.]), [ab.CrystalSite(0, "Cu", "Cu", (0, 0, 0), (0, 0, 0), is_magnetic=True), ab.CrystalSite(1, "O", "O", (.5, .2, 0), (1.5, 1.6, 0))])
    for nm, n, J, chi, T in (("8 spins, 3 states", 8, 1., 3, 1.5), ("random J, 7 spins, 3 states", 7, j, 3, 1.5*j), ("control, 6 spins, 24 states", 6, 1., 24, 5.)):
        H, O = _vferm_spins(n, [(i, i+1, (J,)*3) for i in range(n-1)]); e, v = np.linalg.eigh(H); p = np.exp(-(e-e[0])/_VFERM_KB/T); p /= p.sum(); M = np.abs(v.conj().T@sum(o[2] for o in O)@v)**2; ex = .3751*4*float(p@M.sum(1))/T/n/.558494   # A = 1 T per mu_B, N_A mu_B = 0.558494 emu T
        mat = ab.AbInitioMaterialModel("chain", cell, exchange_bonds=[ab.ExchangeBond3D(0, 0, (1, 0, 0), J*np.eye(3))], g_tensors={0: 2.*np.eye(3)}, hyperfine_couplings=[ab.HyperfineCouplingEntry(1, np.eye(3), 0)])
        q, why, w = _vferm_try(lambda: mat.simulate_many_body_nmr(1, [T], supercell=(n, 1, 1), bc=("open",)*3, thermo_solver="purification", chi_max=chi)); x = float("nan") if q is None else float(q["knight_shift_along_field"][0])
        right = abs(x-ex) < .15*ex; sure = q is not None and q.get("converged", True) is not False and not w and not q.get("warnings"); ok &= (right and sure) if nm.startswith("control") else (right or not sure); out.append(f"Knight shift, {nm}, J = {J:g} meV: {x:.4f} (exact {ex:.4f}), warnings {None if q is None else q.get('warnings')}{why}")
    return ok, "; ".join(out)

@check("V16-22", "Kondo ring, own diagonalisation of the sector: when its two lowest levels coincide, the state is one of several and quantities such as the spin correlation of a single bond are arbitrary; the ed certificate must not say "
       "ground_state_degenerate = False (True or a warning about the degeneracy is ok, but not for the control)")
def _():
    from equipoise.lab import SpinModelSpec as S, run_experiment as R
    r = _vferm_rng(21); ok = True; out = []
    for nm, L, J, N, sz, ring in (("ring of 3", 3, 1., 2, 1, True), ("random J, ring of 3", 3, round(r.uniform(.4, 1.6), 2), 2, -1, True), ("random J, ring of 5", 5, round(r.uniform(.5, 3), 2), 2, 3, True), ("ring of 4", 4, 1.5, 2, 2, True), ("control, open chain of 3", 3, 1., 2, 1, False)):
        e = _vferm_kondo(L, J, N, sz, ring=ring, low=2); deg = bool(e[1]-e[0] < 1e-9); q = R(S(family="kondo_lattice_1d", n_sites=L, J_K=J, n_elec=N, two_sz=sz, bc_x="periodic" if ring else "open"), solver="ed"); c = q["certificate"]; says = c.get("ground_state_degenerate"); told = bool(c.get("degeneracy_warning"))
        ok &= _vferm_near(q["observables"]["energy"], e[0], 1e-7) and deg == ring and (says is True or told if deg else not says and not told); out.append(f"{nm}, J_K = {J:g}, {N} electrons: own levels {e[0]:.6f}, {e[1]:.6f}, ground_state_degenerate {says}, warning {told}")
    return ok, "; ".join(out)

@check("V16-23", "free electrons (U = 0) on a ring with a half-filled level pair: the ground state is degenerate and in general no single determinant, so the connected pair correlations are not zero; the text in dominant_pairing_candidate must not say that "
       "they vanish or are zero while the run reports values that are not zero (a text that names the degeneracy, or says that they are not zero, is ok); closed shells: zero")
def _():
    from equipoise.lab import SpinModelSpec as S, run_experiment as R
    ok = True; out = []
    for nm, L, n in (("ring of 8", 8, 2), ("ring of 4", 4, 2), ("ring of 12", 12, 2), ("control, ring of 6", 6, 3), ("control, ring of 6", 6, 1)):
        lv = np.sort(-2*np.cos(2*math.pi*np.arange(L)/L)); deg = bool(lv[n]-lv[n-1] < 1e-9); o = R(S(family="hubbard_1d", n_sites=L, U=0., n_up=n, n_down=n, bc_x="periodic"), solver="ed", seed=2)["observables"]
        v = max(float(np.max(np.abs(np.asarray(o[k], float)))) for k in ("pair_swave_conn", "pair_bond_singlet_conn", "pair_triplet_pwave_conn")); txt = str(o.get("dominant_pairing_candidate")).lower(); says = ("vanish" in txt or "zero" in txt) and "not " not in txt and "degenera" not in txt; ok &= (not says or v < 1e-6) if deg else v < 1e-6
        out.append(f"{nm}, ({n},{n}): {'degenerate' if deg else 'closed shell'}, largest connected value {v:.4f}, text says zero: {says}")
    return ok, "; ".join(out)

@check("V16-24", "s+- pairing means opposite signs in the bonding and the antibonding band: a multilayer result that reports no such sign change (s_pm_sign_reversal_verified False and no band sums) must not name the regime s+- (spm), but must name some regime; where two layers have the sign change, the name stays")
def _():
    from equipoise.lab import SpinModelSpec as S, run_experiment as R
    r = _vferm_rng(23); ok = True; out = []
    for nm, l1, nl, U, tp, nu in (("3 layers", 2, 3, 6., 1.6, 2), ("4 layers", 2, 4, 6., 1.6, 2), ("random, 3 layers", 2, 3, round(r.uniform(4, 9), 1), round(r.uniform(1.4, 2.2), 2), 2), ("control, 2 layers", 3, 2, 6., 1.6, 2), ("control, 2 layers, sign change found", 4, 2, 8., .6, 2)):
        o = R(S(family="multilayer_hubbard_2d", l1=l1, l2=1, n_layers=nl, U=U, t_perp=tp, n_up=nu, n_down=nu), solver="ed")["observables"]; lab, ver, ba = str(o.get("dominant_pairing_regime")), o.get("s_pm_sign_reversal_verified"), o.get("pair_interband_BA_conn"); ok &= bool(o.get("dominant_pairing_regime")) and (("spm" in lab and ver is True) if "found" in nm else not ("spm" in lab and ver is not True))
        out.append(f"{nm}, U = {U:g}, t_perp = {tp:g}: {lab}, sign change {ver}, interband value {ba}")
    return ok, "; ".join(out)

@check("V16-25", "two layers with 3 sites each, one electron of each spin, own diagonalisation: half_cut_entropy must be the entropy between two sets of whole sites, and the same in ed and in mps for the same state (no value is ok)")
def _():
    from equipoise.lab import SpinModelSpec as S, run_experiment as R
    r = _vferm_rng(20); ok = True; out = []
    def cuts(lx, U, tp):   # sites (x, layer) = x + lx*layer; entropies of all sets of 1 .. L/2 whole sites for one up and one down electron
        L = 2*lx; b = [(x+lx*l, x+1+lx*l, 1.) for x in range(lx-1) for l in (0, 1)] + [(x, x+lx, tp) for x in range(lx)]; st = _vferm_basis([(range(L), 1), (range(L, 2*L), 1)]); g = np.linalg.eigh(_vferm_dense(st, _vferm_hub(L, b, U)))[1][:, 0]; S0 = {}
        for m in range(1, L//2+1):
            for A in itertools.combinations(range(L), m):
                w = sum((1 << a) | (1 << (a+L)) for a in A); x, y = st & w, st & ~w; M = np.zeros((len(st),)*2); M[np.searchsorted(np.unique(x), x), np.searchsorted(np.unique(y), y)] = g; p = np.linalg.svd(M, compute_uv=False)**2; p = p[p > 1e-14]; S0[A] = float(-p@np.log(p))
        return S0
    for nm, lx, U, tp in (("3 x 1 x 2", 3, 4., .6), ("random, 3 x 1 x 2", 3, round(r.uniform(2, 8), 2), round(r.uniform(.4, 1.4), 2)), ("control, 2 x 1 x 2", 2, 4., .6)):
        c = cuts(lx, U, tp); x = [R(S(family="multilayer_hubbard_2d", l1=lx, l2=1, n_layers=2, U=U, t_perp=tp, n_up=1, n_down=1), solver=s, chi_max=32)["observables"].get("half_cut_entropy") for s in ("ed", "mps")]; near = [min(abs(_vferm_num(y)-z) for z in c.values()) for y in x]
        ok &= all((y is None and not nm.startswith("control")) or d < 2e-3 for y, d in zip(x, near)) and (None in x or abs(x[0]-x[1]) < 2e-3); out.append(f"{nm}, U = {U:g}, t_perp = {tp:g}: ed {x[0]}, mps {x[1]} (nearest exact values of whole-site cuts: distance {near[0]:.4f}, {near[1]:.4f})")
    return ok, "; ".join(out)

# ==================== V16-26 to V16-70: t-J model, lattice assembly, Raman, RIXS, zero-temperature S(q,w), XXZ and spin-1 chains

def _vtjs_rng(k):
    import numpy as np
    return np.random.default_rng([int(os.environ.get("AUDIT_SEED", "16")), k])

def _vtjs_cmp(out, name, f, exact, tol=1e-6, told=None, quiet=None):
    """run f and compare the number with the exact one (absolute tolerance); told: pattern; a ValueError or a warning whose text matches it also counts as right; quiet: pattern; a warning that matches it is wrong here, because nothing is wrong with this input"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: v, e = float(f()), None
        except Exception as x: v, e = None, x
    said = bool(told) and any(re.search(told, t, re.I) for t in ([str(e)] if isinstance(e, (ValueError, NotImplementedError)) else [str(m.message) for m in w] if e is None else []))
    if e is not None: out.append(f"{name}: " + (f"refused ({str(e)[:50]}...)" if said else f"{type(e).__name__}: {str(e)[:90]}")); return said
    loud = bool(quiet) and any(re.search(quiet, str(m.message), re.I) for m in w)
    good = abs(v-exact) <= tol and not loud; out.append(f"{name}: {v:.5f} (exact {exact:.5f})" + (" with a warning" if said else " with a warning that is not right here" if loud else "")); return bool(good or said)

def _vtjs_grid(lx, ly=1, nl=1, px=False, py=False):
    """my own bonds of an lx x ly x nl block, site (x*ly + y)*nl + layer, each from a site to its neighbour in +x, +y or +layer: list of (i, j, is_rung)"""
    I = lambda x, y, l: (x*ly+y)*nl+l; b = []
    for x in range(lx):
        for y in range(ly):
            for l in range(nl):
                if x+1 < lx or (px and lx > 2): b.append((I(x, y, l), I((x+1) % lx, y, l), False))
                if y+1 < ly or (py and ly > 2): b.append((I(x, y, l), I(x, (y+1) % ly, l), False))
                if l+1 < nl: b.append((I(x, y, l), I(x, y, l+1), True))
    return b

def _vtjs_tj(n, N, bonds, D=(0, 0, 0), h=(0, 0, 0), eps=None):
    """own diagonalisation of the t-J model with N electrons (None: every N); bonds (i, j, t, J): H = sum -t (c^+_i c_j + h.c.) + J (S_i S_j - n_i n_j/4) + D (S_i x S_j)
    - sum h_i S_i + sum eps_i n_i; basis state = product of c^+ in the order of the sites. Returns levels, states, occupations (0 empty, 1 up, 2 down)"""
    import itertools, numpy as np
    B = np.array([b for b in itertools.product((0, 1, 2), repeat=n) if N is None or n-b.count(0) == N]); d = len(B); w = 3**np.arange(n); code = B@w; ix = np.full(3**n, -1); ix[code] = np.arange(d)
    occ = (B > 0)*1.; h = np.broadcast_to(np.asarray(h, float), (n, 3)); H = np.diag(occ@np.asarray(np.zeros(n) if eps is None else eps, float)).astype(complex); S = []
    for i in range(n):
        p = np.zeros((d, d)); k = np.nonzero(B[:, i] == 2)[0]; p[ix[code[k]-w[i]], k] = 1; S.append(((p+p.T)/2, (p-p.T)/2j, np.diag((B[:, i] == 1)*.5-(B[:, i] == 2)*.5)))
        H -= sum(h[i, a]*S[i][a] for a in range(3))
    for i, j, t, J in bonds:
        for s in (1, 2):
            k = np.nonzero((B[:, j] == s) & (B[:, i] == 0))[0]; g = -t*(-1.)**occ[k][:, min(i, j)+1:max(i, j)].sum(1); r = ix[code[k]+s*(w[i]-w[j])]; H[r, k] += g; H[k, r] += g
        H += J*sum(S[i][a]@S[j][a] for a in range(3)) - np.diag(J/4*occ[:, i]*occ[:, j])
        for a in range(3):
            if D[a]: b, c = (a+1) % 3, (a+2) % 3; H += D[a]*(S[i][b]@S[j][c]-S[i][c]@S[j][b])
    e, v = np.linalg.eigh(H); return e, v, B

def _vtjs_run(solver, spec, key="energy", **k):
    import equipoise as eq
    return eq.run_experiment(spec if not isinstance(spec, dict) else eq.SpinModelSpec(**spec), solver=solver, **k)["observables"][key]

def _vtjs_S(d):
    """spin matrices x, y, z for d = 2 (spin 1/2) or 3 (spin 1)"""
    import numpy as np
    s = (d-1)/2; m = s-np.arange(d); p = np.diag(np.sqrt(s*(s+1)-m[1:]*(m[1:]+1)), 1); return (p+p.T)/2, (p-p.T)/2j, np.diag(m)

def _vtjs_one(O, i, v):
    """one-site operator O on site i (site 0 leftmost) applied to v of shape (d^n, ...)"""
    import numpy as np
    d = len(O); return np.einsum("ab,ibj->iaj", O, v.reshape(d**i, d, -1)).reshape(v.shape)

def _vtjs_H(n, bonds, h=(0, 0, 0), v=None, d=2):
    """H v for H = sum S_i M S_j - sum h_i S_i with bonds (i, j, M), M a number or a 3x3 matrix; without v the full matrix"""
    import numpy as np
    S = _vtjs_S(d); v = np.eye(d**n, dtype=complex) if v is None else v; o = np.zeros(v.shape, complex); h = np.broadcast_to(np.asarray(h, float), (n, 3))
    for i, j, M in bonds:
        M = M*np.eye(3) if np.ndim(M) == 0 else np.asarray(M, float)
        for a in range(3):
            if M[a].any(): o += _vtjs_one(S[a], i, _vtjs_one(sum(M[a, b]*S[b] for b in range(3)), j, v))
    for i in range(n):
        if h[i].any(): o -= _vtjs_one(sum(h[i, a]*S[a] for a in range(3)), i, v)
    return o

def _vtjs_lat(kind, l1, l2, px=False, py=False):
    """my own positions and the periods of a triangular, kagome or honeycomb block; the first cell index runs fastest for tri and kag, the second for hon"""
    import numpy as np
    r = 3**.5; a, b, B = map(np.array, {"tri": ([1., 0], [.5, r/2], [[0., 0]]), "kag": ([1., 0], [.5, r/2], [[0., 0], [.5, 0], [.25, r/4]]), "hon": ([-r/2, -1.5], [r/2, -1.5], [[0., 0], [0, 1.]])}[kind])
    return np.array([i*a+j*b+s for i, j in ([(i, j) for i in range(l1) for j in range(l2)] if kind == "hon" else [(i, j) for j in range(l2) for i in range(l1)]) for s in B]), [l1*a]*bool(px)+[l2*b]*bool(py)

def _vtjs_nn(pos, per, dist):
    """all pairs (i, j, vector from i to j) at this distance, over all periodic images"""
    import itertools, numpy as np
    s = [sum((c*p for c, p in zip(k, per)), np.zeros(pos.shape[1])) for k in itertools.product((-1, 0, 1), repeat=len(per))]
    return [(i, j, pos[j]+t-pos[i]) for i in range(len(pos)) for j in range(i+1, len(pos)) for t in s if abs(np.linalg.norm(pos[j]+t-pos[i])-dist) < 1e-6]

def _vtjs_kit(bonds, J, K, G=0.):
    """honeycomb bonds (i, j, vector) with matrices J 1 + K + Gamma of the bond direction: x along (-sqrt3/2, -1/2), y along (sqrt3/2, -1/2), z along (0, 1)"""
    import numpy as np
    o = []; e = np.array([[-3**.5/2, -.5], [3**.5/2, -.5], [0, 1.]])
    for i, j, d in bonds: c = int(np.argmax(abs(e@d))); a, b = (c+1) % 3, (c+2) % 3; M = J*np.eye(3); M[c, c] += K; M[a, b] += G; M[b, a] += G; o.append((i, j, M))
    return o

def _vtjs_at(spec, pos, vac):
    """my numbers of the sites that the package numbers vac on a triangular or kagome block (found by their positions; spec without vacancies)"""
    import numpy as np
    d = np.linalg.norm(pos[:, None]-np.asarray(spec.to_frustrated_2d_model().site_positions, float)[None, list(vac), :2], axis=2) if vac else np.zeros((1, 0)); assert (d.min(0) < 1e-6).all(); return tuple(int(i) for i in d.argmin(0))

def _vtjs_drop(pos, bonds, vac):
    """the block without the sites vac: positions and bonds, numbered over the sites that are left"""
    a = [i for i in range(len(pos)) if i not in vac]; return pos[a], [(a.index(b[0]), a.index(b[1])) + tuple(b[2:]) for b in bonds if b[0] in a and b[1] in a]

_vtjs_fill = "canonical|filling|n_holes|n_elec|electron|(?<!w)hole"

def _vtjs_kh(n, pos, bonds, h, q, gam, eta, ei, eo, wl, win=0., al=-1.):
    """own Kramers-Heisenberg sum with full matrices, averaged over the ground states: core hole at site j adds al * (all bonds of j); amplitude sum_j e^{-i q r_j}/sqrt(n)
    [(eo* . ei) G_j + (N.S_j G_j + G_j N.S_j)/2], N = i eo* x ei. Returns the loss spectrum without the elastic line and the elastic weight"""
    import numpy as np
    H = _vtjs_H(n, bonds, h); e, v = np.linalg.eigh(H); g = e-e[0] < 1e-8; S = _vtjs_S(2); ei, eo = (np.asarray(x, complex)/np.linalg.norm(x) for x in (ei, eo)); N = 1j*np.cross(eo.conj(), ei); s = sum(N[a]*S[a] for a in range(3)); A = 0
    for j in range(n):
        G = np.linalg.inv((e[0]+win+1j*gam)*np.eye(len(H))-H-al*_vtjs_H(n, [b for b in bonds if j in b[:2]], v=np.eye(len(H), dtype=complex))); x = G@v[:, g]
        A = A+np.exp(-1j*np.dot(pos[j], q))/n**.5*(np.vdot(eo, ei)*x+.5*(_vtjs_one(s, j, x)+G@_vtjs_one(s, j, v[:, g].astype(complex))))
    c = (abs(v.conj().T@A)**2).sum(1)/g.sum(); return np.array([(c[~g]*eta/np.pi/((w-(e[~g]-e[0]))**2+eta**2)).sum() for w in wl]), float(c[g].sum())

def _vtjs_ths(n, pos, bonds, h, qs, T):
    """own thermal equal-time S(q) = sum_a <S^a(-q) S^a(q)>/n (T in K, energies in meV; T = 0: mean over the ground states)"""
    import numpy as np
    e, v = np.linalg.eigh(_vtjs_H(n, bonds, h)); p = np.exp(-(e-e[0])/(1e3*KB*T)) if T else (e-e[0] < 1e-8)*1.; p /= p.sum(); S = _vtjs_S(2); k = p > 1e-12; o = []
    for q in qs: ph = np.exp(1j*np.asarray(pos).reshape(n, -1)@np.atleast_1d(q)); o.append(sum(float((abs(sum(ph[i]*_vtjs_one(S[a], i, v[:, k].astype(complex)) for i in range(n)))**2).sum(0)@p[k]) for a in range(3))/n)
    return o

def _vtjs_ram(n, bonds, h, ei, eo):
    """own Loudon-Fleury Raman weight at T = 0 for bonds (i, j, M, vector): R = sum (ei . d)(eo* . d) S_i M S_j with unit vectors; returns the ground energy and the inelastic weight, averaged over the ground states"""
    import numpy as np
    ei, eo = (np.asarray(x, complex)/np.linalg.norm(x) for x in (ei, eo)); e, v = np.linalg.eigh(_vtjs_H(n, [b[:3] for b in bonds], h)); g = e-e[0] < 1e-8; o = []
    for i, j, M, d in bonds: d = np.r_[d, 0, 0][:3]/np.linalg.norm(d); o.append((i, j, (M*np.eye(3) if np.ndim(M) == 0 else M), (ei@d)*(eo.conj()@d)))
    x = sum(c*_vtjs_H(n, [(i, j, M)], v=v[:, g].astype(complex)) for i, j, M, c in o); w = abs(v.conj().T@x)**2; return float(e[0]), float(w[~g].sum()/g.sum())

def _vtjs_s1(L, M, J=1., D=0., h=0., per=False, k=2):
    """own k lowest levels of a spin-1 chain H = J sum S_i S_j + D sum (S^z)^2 - h S^z in the sector S^z = M (full matrix up to dimension 900, own Lanczos above)"""
    import numpy as np
    c = np.arange(3**L); d = np.array([c//3**i % 3-1 for i in range(L)]); K = c[d.sum(0) == M]; n = len(K); d = d[:, K]; pos = np.full(3**L, -1); pos[K] = np.arange(n); g = D*(d**2).sum(0)-h*M; T = []
    for i in range(L if per else L-1):
        j = (i+1) % L; g = g+J*d[i]*d[j]
        for a, b in ((i, j), (j, i)): x = np.nonzero((d[a] < 1) & (d[b] > -1))[0]; T.append((pos[K[x]+3**a-3**b], x))
    if n <= 900:
        H = np.diag(g*1.)
        for r, x in T: H[r, x] += J
        return np.linalg.eigvalsh(H)[:k]
    r = np.concatenate([t[0] for t in T]); x = np.concatenate([t[1] for t in T]); v = np.random.default_rng(1).normal(size=n); V = np.zeros((130, n)); V[0] = v/np.linalg.norm(v); A = []; B = []
    for m in range(130):
        w = g*V[m]+J*np.bincount(r, V[m][x], n); A.append(V[m]@w)
        for _ in "ab": w -= V[:m+1].T@(V[:m+1]@w)
        B.append(np.linalg.norm(w))
        if m == 129 or B[-1] < 1e-9: break
        V[m+1] = w/B[-1]
    return np.linalg.eigvalsh(np.diag(A)+np.diag(B[:-1], 1)+np.diag(B[:-1], -1))[:1]

def _vtjs_txt(r):
    """texts, flags that are set and lists in the observables and the certificate of a run"""
    return " | ".join(f"{a}: {b}" for d in (r["observables"], r.get("certificate") or {}) for a, b in d.items() if isinstance(b, str) or b is True or isinstance(b, (list, tuple)) and len(b))

def _vtjs_s1run(solver, **k):
    """observables, and all texts of a run (warnings, observables, certificate)"""
    import equipoise as eq
    q = {x: k.pop(x) for x in ("chi_max", "n_sweeps", "compute_gap", "seed") if x in k}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); r = eq.run_experiment(eq.SpinModelSpec(family="spin1_haldane_chain", **k), solver=solver, **q)
    return r["observables"], " | ".join([str(m.message) for m in w]+[_vtjs_txt(r)])

_vtjs_no = r"not[ _](all[ _]|been[ _])?(checked|compared|solved)|unchecked|skipped|ground_state_missed: True|lower (energy|sector)|not the ground state"

def _vtjs_low(f, v, m=90):
    """own lowest eigenvalue of a Hermitian operator f from the start vector v (Lanczos with full orthogonalisation)"""
    import numpy as np
    V = [v/np.linalg.norm(v)]; A = []; B = []
    for _ in range(m):
        w = f(V[-1]); A.append(np.vdot(V[-1], w).real); Q = np.array(V)
        for _ in "ab": w = w-Q.T@(Q.conj()@w)
        B.append(np.linalg.norm(w))
        if B[-1] < 1e-10: break
        V.append(w/B[-1])
    return float(np.linalg.eigvalsh(np.diag(A)+np.diag(B[:len(A)-1], 1)+np.diag(B[:len(A)-1], -1))[0])

def _vtjs_chi0(n, J=None):
    """levels and M^2 of the open Heisenberg chain with J = 1, or of the t-J chain with t = 1 and any number of electrons"""
    import numpy as np
    if J is not None: e, v, B = _vtjs_tj(n, None, [(i, i+1, 1., J) for i in range(n-1)]); m = ((B == 1)*.5-(B == 2)*.5).sum(1)
    else: e, v = np.linalg.eigh(_vtjs_H(n, [(i, i+1, 1.) for i in range(n-1)])); m = n/2-np.array([bin(i).count("1") for i in range(2**n)])
    return e, abs(v.T)**2@m**2

@check("V16-26", "own diagonalisation (3^n basis) of t-J clusters with a DM vector D (S_i x S_j) on every bond, taken from a site to its neighbour in +x or +y (+layer on rungs): "
       "3 x 2 and 2 x 3 clusters, a cylinder and a bilayer (same energy when x and y are exchanged), a 4 x 2 cylinder without site 1, and a graph from custom_bonds with D from the first to the second site of each bond "
       "(for the last two a refusal or a warning that names Dm is also ok)")
def _():
    from equipoise.lab import SpinModelSpec as S
    r = _vtjs_rng(1); out = []; ok = True
    rnd = tuple(float(x) for x in r.uniform(.2, .8, 3)*r.choice([-1, 1], 3)); J0 = float(r.uniform(.3, .8))
    for nm, (lx, ly, nl), px, py, nu, nd, J, D, hz in (("chain of 5", (5, 1, 1), 0, 0, 2, 1, .7, (.25, -.4, .6), .5), ("2x3", (2, 3, 1), 0, 0, 2, 2, .5, (0., 0., .8), 0.), ("3x2", (3, 2, 1), 0, 0, 2, 2, .5, (0., 0., .8), 0.),
            ("3x2, 5 electrons", (3, 2, 1), 0, 0, 3, 2, .4, (0., 0., .4), 0.), ("3x2, ring along x", (3, 2, 1), 1, 0, 2, 2, .5, (0., 0., 1.2), 0.), ("2x3, ring along y", (2, 3, 1), 0, 1, 2, 2, .5, (0., 0., 1.2), 0.),
            ("3x1x2 bilayer", (3, 1, 2), 0, 0, 2, 2, .7, (.25, -.4, .6), .5), ("3x2, random D", (3, 2, 1), 0, 0, 2, 1, J0, rnd, .3)):
        ex = _vtjs_tj(lx*ly*nl, nu+nd, [(i, j, .6, .9) if z else (i, j, 1., J) for i, j, z in _vtjs_grid(lx, ly, nl, px, py)], D, (0, 0, hz))[0][0]
        k = dict(family="tj_lattice", l1=lx, l2=ly, bc_x="periodic" if px else "open", bc_y="periodic" if py else "open", J=J, Dm=D, hz=hz, n_up=nu, n_down=nd, **(dict(n_layers=nl, t_perp=.6, J_perp=.9) if nl > 1 else {}))
        ok &= _vtjs_cmp(out, nm, lambda: _vtjs_run("ed", S(**k)), ex)
    a = [0, 2, 3, 4, 5, 6, 7]; cyl = [(a.index(i), a.index(j)) for i, j, _ in _vtjs_grid(4, 2, 1, 1, 0) if 1 not in (i, j)]; fan = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4), (0, 2)]
    for nm, n, b, k in (("4x2 cylinder, site 1 missing", 7, cyl, dict(l1=4, l2=2, bc_x="periodic", bc_y="open", J=.5, vacancy_sites=(1,))), ("5-site graph", 5, fan, dict(custom_hoppings=[(i, j, 1.) for i, j in fan], custom_bonds=[(i, j, .5) for i, j in fan]))):
        ex = _vtjs_tj(n, 3, [(i, j, 1., .5) for i, j in b], (0., 0., 1.2))[0][0]
        ok &= _vtjs_cmp(out, nm, lambda: _vtjs_run("ed", S(family="tj_lattice", Dm=(0., 0., 1.2), n_up=2, n_down=1, **k)), ex, told="Dm|Dzyalosh")
    return ok, "ground energy, " + "; ".join(out)

@check("V16-27", "own sums over the exact levels of t-J clusters: the equal-time S^zz(q) at 18 K (integral of S(q,w) over w, divided by 2 pi) must belong to the number of electrons that was asked for (refusal or a warning about the ensemble or the filling ok); "
       "controls: a spin chain (no such warning), and t-J without holes at a large chemical potential, where both ensembles agree")
def _():
    import numpy as np
    from equipoise.lab import SpinModelSpec as S
    from equipoise.tj_model import TJLatticeModel as M
    from equipoise.thermo_dynamics import run_finite_t_spin_dynamics as FT
    from equipoise.metts import run_metts_thermodynamics as ME
    kT = 1e3*KB*18.; w = np.linspace(-28, 28, 561); out = []; ok = True; J0 = float(_vtjs_rng(2).uniform(.5, 1.))
    def own(lx, ly, nh, J, t=1.):
        n = lx*ly; e, v, B = _vtjs_tj(n, n-nh, [(i, j, t, J) for i, j, _ in _vtjs_grid(lx, ly)]); p = np.exp(-(e-e[0])/kT); p /= p.sum(); s = ((B == 1)*.5-(B == 2)*.5)@np.array([(-1.)**(x+y) for x in range(lx) for y in range(ly)])
        return float(abs(v)**2@p@s**2/n), float(p@e/n)
    def sq(m, q): x = FT(m, [18.], q_vectors=[q], components=("z",), observable="spin", omegas_meV=w, t_max_meV_inv=.6, dt_meV_inv=.1, eta_broadening_meV=4., chi_cool=12); return np.trapezoid(np.ravel(x.sqw_total), w)/2/np.pi
    P = [np.pi]; k = dict(bc_x="open", bc_y="open")
    for nm, lx, ly, nh, J, m in (("3-chain", 3, 1, 0, .8, S(family="tj_lattice", l1=3, l2=1, J=.8, n_holes=0, **k)), ("3-chain", 3, 1, 2, .8, S(family="tj_lattice", l1=3, l2=1, J=.8, n_holes=2, **k)), ("2x2", 2, 2, 2, J0, M(lx=2, ly=2, J=J0, n_holes=2, **k))):
        e = own(lx, ly, nh, J)[0]; ok &= _vtjs_cmp(out, f"S(pi) {nm}, {nh} holes", lambda: sq(m, P*(1+(ly > 1))), e, .03*e, _vtjs_fill)
    ok &= _vtjs_cmp(out, "energy per site from METTS, 4-chain without holes", lambda: ME(S(family="tj_lattice", l1=4, l2=1, J=.8, n_holes=0, **k), [18.], n_samples=24, compute_susceptibility=False).internal_energy_per_site_meV[0], own(4, 1, 0, .8)[1], .03, _vtjs_fill)
    e = own(4, 1, 0, .8, 0.)[0]; ok &= _vtjs_cmp(out, "control: spin chain", lambda: sq(S(family="heisenberg_xyz_chain", n_sites=4, bc_x="open", Jx=.8, Jy=.8, Jz=.8), P), e, .03*e, quiet=_vtjs_fill)
    e = own(3, 1, 0, .8)[0]; ok &= _vtjs_cmp(out, "control: t-J 3-chain without holes, mu = 40", lambda: sq(M(lx=3, ly=1, bc_x="open", J=.8, mu=40., n_holes=0), P), e, .03*e, _vtjs_fill)
    return ok, "; ".join(out)

@check("V16-28", "own thermal sums of open t-J chains at 14 K: run_purification_thermodynamics with a filling in the spec must give the energy at this filling, or warn that it does not keep the filling, as it does for n_holes at mu = 0 (refusal ok); with mu, and with n_holes in the metadata; controls: no filling, and n_holes at mu = 0")
def _():
    import numpy as np
    from equipoise.lab import SpinModelSpec as S
    from equipoise.purification import run_purification_thermodynamics as PU
    out = []; ok = True; j0 = float(_vtjs_rng(41).uniform(.4, 1.)); kT = 1e3*KB*14.
    def u(n, N, J, mu): e, v, B = _vtjs_tj(n, N, [(i, i+1, 1., J) for i in range(n-1)], eps=[-mu]*n); p = np.exp(-(e-e[0])/kT); p /= p.sum(); return float(p@e)/n, float(abs(v)**2@p@(B > 0).sum(1))/n
    for nm, n, N, J, mu, kw in (("control: no filling", 3, None, .4, 0., {}), ("control: 1 hole, mu = 0", 3, 2, .4, 0., dict(n_holes=1)), ("1 hole, mu = 0.8", 3, 2, .4, .8, dict(n_holes=1, mu=.8)), ("2 holes, mu = 1.2", 4, 2, j0, 1.2, dict(n_holes=2, mu=1.2)), ("metadata n_holes = 2", 3, 1, .4, 0., dict(metadata=dict(n_holes=2)))):
        a, c = u(n, N, J, mu)
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try: r = PU(S(family="tj_lattice", l1=n, l2=1, bc_x="open", J=J, **kw), [14.], chi_max=20, compute_susceptibility=False)
            except ValueError as e: ok &= N is not None and bool(re.search(_vtjs_fill, str(e), re.I)); out.append(f"{nm}: refused ({str(e)[:60]})"); continue
        x = float(r.internal_energy_per_site_meV[0]); said = bool(re.search(_vtjs_fill, " ".join(str(m.message) for m in W), re.I))
        good = min(abs(x-z) for z in (a, a+mu*c)) < .01; ok &= good or said and N is not None; out.append(f"{nm}: u = {x:.4f} (exact {a:.4f}" + (f", without the term mu n {a+mu*c:.4f}" if mu else "") + ")" + (" with a warning" if said else ", no warning"))
    return bool(ok), "; ".join(out)

@check("V16-29", "own diagonalisation of the t-J model with D (S_i x S_j): pair binding energy E(N-2) + E(N) - 2 E(N-1), energy at finite T (three methods) and ground energy behind the spectra of a spec with Dm (refusal or a warning that names Dm ok); control: the same calls with Dm = 0, no such warning")
def _():
    import numpy as np
    from equipoise.lab import SpinModelSpec as S
    from equipoise.tj_model import compute_tj_pair_binding as PB, run_tj_thermodynamics as TH, compute_tj_dynamical_response as DY
    from equipoise.purification import run_purification_thermodynamics as PU
    from equipoise.metts import run_metts_thermodynamics as ME
    out = []; ok = True; r = _vtjs_rng(3); D0 = tuple(float(x) for x in r.uniform(.4, .9, 3)); kT = 1e3*KB*9.
    for n, per, J, D in ((4, 0, .5, (0., 0., 1.)), (5, 1, .7, D0), (4, 0, .5, (0., 0., 0.))):
        b = [(i, j, 1., J) for i, j, _ in _vtjs_grid(n, px=per)]; E = {N: _vtjs_tj(n, N, b, D)[0] for N in (n-2, n-1, n)}; p = np.exp(-(E[n-2]-E[n-2][0])/kT); g = _vtjs_tj(n, None, b, D)[0]; pg = np.exp(-(g-g[0])/kT)
        k = dict(family="tj_lattice", l1=n, l2=1, bc_x="periodic" if per else "open", J=J, Dm=D); s = S(n_holes=2, **k); t = f"{n}-{'ring' if per else 'chain'}, D = ({', '.join(f'{x:.2f}' for x in D)}): "; dm = dict([("told" if any(D) else "quiet", r"\bDm\b|Dzyalosh")])
        ok &= _vtjs_cmp(out, t+"pair binding", lambda: PB(s)["pair_binding_energy"], E[n-2][0]+E[n][0]-2*E[n-1][0], 1e-5, **dm)
        ok &= _vtjs_cmp(out, "u(9 K) with 2 holes", lambda: TH(s, temperatures_K=[9.]).internal_energy_per_site_meV[0], p@E[n-2]/p.sum()/n, 1e-4, **dm)
        ok &= _vtjs_cmp(out, "E0 of the spectrum", lambda: DY(s, [[.7]], np.linspace(0, 5, 6))["ground_energy"], E[n-2][0], 1e-5, **dm)
        if not per: ok &= _vtjs_cmp(out, "u(9 K) at mu = 0 from purification", lambda: PU(S(**k), [9.], compute_susceptibility=False).internal_energy_per_site_meV[0], pg@g/pg.sum()/n, 2e-3, **dm)
    e = _vtjs_tj(4, None, [(i, i+1, 1., .5) for i in range(3)], (0, 0, 2.))[0]; p = np.exp(-(e-e[0])/kT/2)
    ok &= _vtjs_cmp(out, "4-chain, D = (0, 0, 2): u(18 K) at mu = 0 from METTS", lambda: ME(S(family="tj_lattice", l1=4, l2=1, bc_x="open", J=.5, Dm=(0., 0., 2.)), [18.], n_samples=40, compute_susceptibility=False).internal_energy_per_site_meV[0], p@e/p.sum()/4, .04, r"\bDm\b|Dzyalosh")
    return ok, "; ".join(out)

@check("V16-30", "own diagonalisation of open t-J chains with a DM vector in a tilted or transverse field: the energy of solver 'auto' (refusal ok); control: field along z")
def _():
    out = []; ok = True; r = _vtjs_rng(4); D0, B0 = (tuple(float(x) for x in r.uniform(.3, .7, 3)) for _ in "ab")
    for nm, n, N, D, B in (("field (0.4, 0, 0)", 4, 3, (0., 0., .5), (.4, 0., 0.)), ("tilted field", 4, 2, (.3, -.4, .5), (.4, .3, -.2)), ("random D and field", 5, 3, D0, B0), ("control: field along z", 4, 3, (.3, -.4, .5), (0., 0., .4))):
        ex = _vtjs_tj(n, N, [(i, i+1, 1., .7) for i in range(n-1)], D, B)[0][0]
        ok &= _vtjs_cmp(out, nm, lambda: _vtjs_run("auto", dict(family="tj_lattice", l1=n, l2=1, bc_x="open", bc_y="open", J=.7, Dm=D, B_cubic=B, n_holes=n-N)), ex, 1e-5, None if "control" in nm else r"\bDm\b|Dzyalosh|\bDM\b")
    return ok, "ground energy with solver 'auto': " + "; ".join(out)

@check("V16-31", "own diagonalisation: t-J multilayers with a field that differs from layer to layer and a missing site (refusal ok); control: the same without the vacancy")
def _():
    out = []; ok = True; r = _vtjs_rng(5); h3 = [float(x) for x in r.uniform(-1.2, 1.2, 3)]
    for lx, nl, lf, vac, nu, nd in ((3, 2, [.5, -.3], 2, 2, 1), (2, 3, [.6, -.4, .9], 1, 2, 1), (2, 3, h3, 4, 2, 1), (3, 2, [.5, -.3], None, 2, 1)):
        n = lx*nl; a = [i for i in range(n) if i != vac]; e, v, B = _vtjs_tj(len(a), nu+nd, [(a.index(i), a.index(j), .5 if z else 1., 1.1 if z else .5) for i, j, z in _vtjs_grid(lx, 1, nl) if i in a and j in a], h=[(0, 0, lf[i % nl]) for i in a])
        k = (abs(v[(B == 1).sum(1) == nu])**2).sum(0) > .5; ex = e[k][0]   # the sector with nu up electrons
        ok &= _vtjs_cmp(out, f"{lx}x1x{nl}, layer fields ({', '.join(f'{x:.2f}' for x in lf)}), " + ("control without vacancy" if vac is None else f"vacancy {vac}"), lambda: _vtjs_run("ed", dict(family="tj_lattice", l1=lx, l2=1, n_layers=nl, bc_x="open", bc_y="open", J=.5, t_perp=.5, J_perp=1.1, n_up=nu, n_down=nd, vacancy_sites=() if vac is None else (vac,), metadata=dict(layer_fields=lf))), ex, 1e-6, None if vac is None else "layer_field|layer-resolved|vacanc")
    return ok, "ground energy, " + "; ".join(out)

@check("V16-32", "invariance: the same keywords for a t-J lattice without a boundary keyword give the same model through SpinModelSpec(...) and SpinModelSpec.from_dict(...), one of my own exact energies for open, cylinder and torus; the same for a Hubbard bilayer; controls: triangular lattice, and t-J with a boundary keyword")
def _():
    import numpy as np
    from equipoise.lab import SpinModelSpec as S
    out = []; ok = True; j0 = float(_vtjs_rng(38).uniform(.3, .9))
    for lx, ly, nl, nh, J, kw in ((2, 3, 1, 2, .4, {}), (3, 3, 1, 6, j0, {}), (1, 3, 2, 3, .5, {}), (2, 3, 1, 2, .4, dict(boundary="cylinder"))):
        d = dict(family="tj_lattice", l1=lx, l2=ly, J=J, n_holes=nh, **(dict(n_layers=nl, J_perp=.3, t_perp=.5) if nl > 1 else {}), **kw); n = lx*ly*nl; e = {k: _vtjs_tj(n, n-nh, [(i, j, .5 if g else 1., .3 if g else J) for i, j, g in _vtjs_grid(lx, ly, nl, a, b)])[0][0] for k, a, b in (("open", 0, 0), ("cylinder", 0, 1), ("torus", 1, 1))}
        x, y = _vtjs_run("ed", S(**d)), _vtjs_run("ed", S.from_dict(d)); ok &= abs(x-y) < 1e-6 and min(abs(x-z) for z in e.values()) < 1e-6; out.append(f"t-J {lx}x{ly}x{nl}, {nh} holes{', boundary given' if kw else ''}: {x:.5f} and {y:.5f} (exact " + ", ".join(f"{k} {v:.5f}" for k, v in e.items()) + ")")
    d = dict(family="multilayer_hubbard_2d", l1=2, l2=3, n_layers=2, U=6., t_perp=.5, n_up=1, n_down=1); e = []; o = np.eye(12)
    for a, b in ((0, 0), (0, 1), (1, 1)):
        h = np.zeros((12, 12))
        for i, j, g in _vtjs_grid(2, 3, 2, a, b): h[i, j] = h[j, i] = -.5 if g else -1.
        e.append(np.linalg.eigvalsh(np.kron(h, o)+np.kron(o, h)+6*np.diag(o.ravel()))[0])
    x, y = _vtjs_run("ed", S(**d), compute_gap=False), _vtjs_run("ed", S.from_dict(d), compute_gap=False); ok &= abs(x-y) < 1e-6 and min(abs(x-z) for z in e) < 1e-6; out.append(f"Hubbard bilayer 2x3x2: {x:.5f} and {y:.5f} (exact open {e[0]:.5f}, cylinder {e[1]:.5f})")
    d = dict(family="triangular_2d", l1=3, l2=3, J=1.); x, y = _vtjs_run("ed", S(**d)), _vtjs_run("ed", S.from_dict(d)); ok &= abs(x-y) < 1e-6; out.append(f"control: triangular 3x3 {x:.5f} and {y:.5f}")
    return bool(ok), "; ".join(out)

@check("V16-33", "own diagonalisation of t-J multilayers with a missing site: the same energy from the constructor, after a JSON round trip, from with_param and from a scan over J; control: the same without the vacancy")
def _():
    import json
    from equipoise.lab import SpinModelSpec as S, scan_parameter
    out = []; ok = True; J1 = float(_vtjs_rng(6).uniform(.3, .9))
    for lx, ly, nl, vac, lp in ((2, 2, 2, 3, (.3, -.2)), (2, 1, 3, 1, None), (2, 1, 2, None, (.3, -.2))):
        n = lx*ly*nl; a = [i for i in range(n) if i != vac]; N = 4 if ly == 2 else 3 if nl == 3 else 2
        ex = [_vtjs_tj(len(a), N, [(a.index(i), a.index(j), .6 if z else 1., .9 if z else J) for i, j, z in _vtjs_grid(lx, ly, nl) if i in a and j in a], eps=[(lp or [0.]*nl)[i % nl] for i in a])[0][0] for J in (.45, J1)]
        s = S(family="tj_lattice", l1=lx, l2=ly, n_layers=nl, bc_x="open", bc_y="open", J=.45, t_perp=.6, J_perp=.9, layer_potentials=lp, vacancy_sites=() if vac is None else (vac,), n_up=N//2+N % 2, n_down=N//2)
        out.append(f"{lx}x{ly}x{nl}, vacancy {vac}")
        for nm, f, e in (("constructor", lambda: _vtjs_run("ed", s), ex[0]), ("JSON", lambda: _vtjs_run("ed", S.from_dict(json.loads(json.dumps(s.to_dict())))), ex[0]), ("with_param", lambda: _vtjs_run("ed", s.with_param("J", J1)), ex[1]),
                ("scan", lambda: list(scan_parameter(s, "J", [.45, J1], solvers=("ed",), compute_gap=False)["points"][1]["runs"].values())[0]["observables"]["energy"], ex[1])): ok &= _vtjs_cmp(out, nm, f, e, 1e-6)
    return ok, "ground energy, " + "; ".join(out)

@check("V16-34", "own diagonalisation of the t-J model on a custom graph with two-dimensional site positions (square, and a random cluster): equal-time S^z correlation at a two-dimensional q from the finite-temperature dynamics, grand canonical at mu = 0 because no filling is given (refusal that names the positions ok); "
       "the default momenta have two components; the random cluster as a TJLatticeModel, which always has a filling (canonical value or a refusal that names the filling ok); control: the 2x2 lattice")
def _():
    import numpy as np
    from equipoise.lab import SpinModelSpec as S
    from equipoise.tj_model import TJLatticeModel as M
    from equipoise.thermo_dynamics import run_finite_t_spin_dynamics as FT
    out = []; ok = True; r = _vtjs_rng(39); kT = 1e3*KB*18.; w = np.linspace(-28, 28, 141); k = dict(components=("z",), observable="spin", omegas_meV=w, t_max_meV_inv=.4, dt_meV_inv=.1, eta_broadening_meV=6., chi_cool=12)
    ps = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]]); sq = [(0, 2), (1, 3), (0, 1), (2, 3)]; pr = r.uniform(0, 2, (4, 2)); br = [(0, 1), (1, 2), (2, 3), (1, 3)]; g = lambda b, x: [(*e, x) for e in b]
    for nm, m, p, b, q in (("control: 2x2 lattice", S(family="tj_lattice", l1=2, l2=2, bc_x="open", bc_y="open", J=.8), ps, sq, [np.pi, np.pi]), ("square as graph", S(family="tj_lattice", custom_hoppings=g(sq, 1.), custom_bonds=g(sq, .8), site_positions=ps.tolist()), ps, sq, [np.pi, np.pi]),
            ("random cluster", M.from_custom_graph(4, g(br, 1.), g(br, .8), n_up=1, n_down=1, site_positions=pr), pr, br, [1.9, -1.2])):
        ex = []
        for N in (None, 2): e, v, B = _vtjs_tj(4, N, [(i, j, 1., .8) for i, j in b]); x = np.exp(-(e-e[0])/kT); x /= x.sum(); ex.append(float(abs(v)**2@x@abs(((B == 1)*.5-(B == 2)*.5)@np.exp(1j*p@q))**2/4))
        ex = ex[:2 if nm[0] == "r" else 1]; h = f"(exact {ex[0]:.4f}" + (f", canonical {ex[1]:.4f})" if ex[1:] else ")")
        try:
            x = FT(m, [18.], q_vectors=[q], **k); v = np.trapezoid(np.ravel(x.sqw_total), w)/2/np.pi; d = np.shape(FT(m, [18.], **{**k, "t_max_meV_inv": .1}).q_vectors)[-1] if "square" in nm else None; ok &= min(abs(v/y-1) for y in ex) < .03 and d in (None, 2); out.append(f"{nm}: {v:.4f} {h}" + (f", {d} components in the default momenta" if d else ""))
        except Exception as e: ok &= isinstance(e, ValueError) and "control" not in nm and ("position" in str(e) or nm[0] == "r" and bool(re.search(_vtjs_fill, str(e), re.I))); out.append(f"{nm}: {type(e).__name__}: {str(e)[:80]} {h}")
    return bool(ok), "; ".join(out)

@check("V16-35", "own free-fermion sums for Kitaev tori without fluxes: with an antiperiodic direction the fermion vacuum is a physical state (own Lanczos in the full spin space gives the same E0 for 5x2 and 4x3 cells), so E0 = -|K|/4 sum of the singular values; "
       "the Raman function with method 'auto' and small MPS settings may not return a higher energy without a warning about convergence; control: method free_majorana")
def _():
    import numpy as np
    from equipoise.lab import SpinModelSpec as S
    from equipoise.rixs_raman import compute_magnetic_raman as RA
    out = []; ok = True; K0 = float(_vtjs_rng(28).uniform(.7, 1.5))
    for l1, l2, K, me in ((5, 2, 1., "free_majorana"), (4, 3, 1., "auto"), (5, 2, 1., "auto"), (3, 4, K0, "auto")):
        E = []
        for a, b in ((1, -1), (-1, 1), (-1, -1)):
            M = np.eye(l1*l2)
            for x in range(l1):
                for y in range(l2): i = x*l2+y; M[i, (x+1) % l1*l2+y] += a if x == l1-1 else 1; M[i, x*l2+(y+1) % l2] += b if y == l2-1 else 1
            E.append(-K/4*np.linalg.svd(M)[1].sum())
        ok &= _vtjs_cmp(out, f"{l1}x{l2} cells, {me}", lambda: RA(S(family="kitaev_honeycomb", l1=l1, l2=l2, bc_x="periodic", bc_y="periodic", K=-K), channel="xx", method=me, chi_gs=8, chi_dyn=8, gs_sweeps=3, gs_trials=1, gs_polish_sweeps=1, n_cheb=10).ground_energy_meV, min(E), 2e-3, **dict([("told" if me == "auto" else "quiet", r"converg|truncat|bond dimension|\bchi")]))
    return ok, "E0 " + "; ".join(out)

@check("V16-36", "own diagonalisation: the integral of the default Raman spectrum, and of the default RIXS spectrum at a core-hole width of 5 J, over the default frequency grid is the inelastic weight within 10 % also for large exchange (triangular 3x2 and kagome 2x1 clusters; warning about the grid ok); control: J = 1 meV")
def _():
    from equipoise.lab import SpinModelSpec as S
    from equipoise.rixs_raman import compute_magnetic_raman as RA, compute_rixs_spectrum as RX
    import numpy as np
    out = []; ok = True; j0 = float(_vtjs_rng(33).uniform(60, 200)); told = "grid|\\beta|broaden|sum rule|resol"; x = np.linspace(-20, 25, 1501)
    for fam, kd, l1, l2, d, J in (("triangular_2d", "tri", 3, 2, 1., 1.), ("triangular_2d", "tri", 3, 2, 1., 90.), ("triangular_2d", "tri", 3, 2, 1., 130.), ("kagome_2d", "kag", 2, 1, .5, 250.), ("triangular_2d", "tri", 3, 2, 1., j0)):
        p, _ = _vtjs_lat(kd, l1, l2); w = _vtjs_ram(len(p), [(i, j, J, v) for i, j, v in _vtjs_nn(p, [], d)], (0, 0, 0), (1, 0, 0), (0, 1, 0))[1]
        def f(): r = RA(S(family=fam, l1=l1, l2=l2, bc_x="open", bc_y="open", J=J), channel="xy"); return np.trapezoid(r.raman_intensity_per_meV, r.omegas_meV)/w
        ok &= _vtjs_cmp(out, f"{kd} {l1}x{l2}, J = {J:.0f} meV: integral / weight", f, 1., .1, None if J == 1. else told)
    p, _ = _vtjs_lat("tri", 3, 2); y = _vtjs_kh(6, p, [(i, j, 1.) for i, j, _ in _vtjs_nn(p, [], 1.)], (0, 0, 0), [1., .7], 5., .1, (1, 0, 0), (0, 1, 0), x)[0]; w = float(np.trapezoid(y, x))
    for J in (1., 90., j0):   # with a width of 5 J the weight is w/J^2
        def f(): r = RX(S(family="triangular_2d", l1=3, l2=2, bc_x="open", bc_y="open", J=J), q_vectors=[[1., .7]], gamma_core_meV=5*J, method="kramers_heisenberg", eps_in=(1, 0, 0), eps_out=(0, 1, 0)); return np.trapezoid(r.rixs_total[0, 0], r.omega_loss_meV)*J**2/w
        ok &= _vtjs_cmp(out, f"RIXS, J = {J:.0f} meV: integral / weight", f, 1., .1, None if J == 1. else told)
    return ok, "; ".join(out)

@check("V16-37", "geometry: with only one of K_x, K_y, K_z the hyperhoneycomb model is a set of separate pairs of spins, and the elastic Raman weights for six polarisations give the tensor M = sum over the bonds of d d^T (d: unit bond vector) exactly. The mean of (d . d')^2 over two bonds, tr(M M')/(tr M tr M'), "
       "does not depend on the axes. Own bond vectors, either of the lattice of edge-sharing octahedra or of the site positions in KitaevHyperhoneycomb3D (the two kinds of zigzag chains at right angles); control: z bonds alone, and x or y with z")
def _():
    import numpy as np
    from equipoise.lab import SpinModelSpec as S
    from equipoise.rixs_raman import compute_magnetic_raman as RA
    c = .5**.5; h = 3**.5; P = dict(xx=(1, 0, 0), yy=(0, 1, 0), zz=(0, 0, 1), xy=(c, c, 0), xz=(c, 0, c), yz=(0, c, c)); out = []; ok = True; K0 = _vtjs_rng(29).uniform(.6, 1.5, 3); M = {}
    G = [dict(x=((0, 1, 1), (0, 1, -1)), y=((1, 0, 1), (1, 0, -1)), z=((1, 1, 0),)), dict(x=((0, h, 1), (h, 0, 1)), y=((0, h, -1), (h, 0, -1)), z=((0, 0, 1),))]
    ex = lambda g, a, b: float(np.mean([np.dot(p, q)**2/np.dot(p, p)/np.dot(q, q) for p in g[a] for q in g[b]]))
    for a, K in zip("xyz", K0):
        s = S(family="hyperhoneycomb_3d", l1=2, l2=2, l3=2, **{f"K{b}": -float(K) if a == b else 0. for b in "xyz"})
        w = {k: RA(s, e_in=e, e_out=e, method="camps_chebyshev", n_cheb=2, chi_gs=2, chi_dyn=2, gs_sweeps=2, gs_trials=1, gs_polish_sweeps=0).elastic_weight**.5 for k, e in P.items()}
        m = np.diag([w["xx"], w["yy"], w["zz"]])
        for k, i, j in (("xy", 0, 1), ("xz", 0, 2), ("yz", 1, 2)): m[i, j] = m[j, i] = w[k]-(m[i, i]+m[j, j])/2
        M[a] = m/np.trace(m)
    v = {a+b: float((M[a]*M[b]).sum()) for a, b in ("xx", "yy", "zz", "xz", "yz", "xy")}; ok = any(all(abs(x-ex(g, *k)) < 2e-3 for k, x in v.items()) for g in G)
    return bool(ok), "mean (d . d')^2: " + ", ".join(f"{k[0]} with {k[1]} bonds {x:.4f} (exact {ex(G[0], *k):.4f} or {ex(G[1], *k):.4f})" for k, x in v.items())

@check("V16-38", "own diagonalisation of J-K-Gamma-J3 honeycomb tori with a side of two cells, where a third-neighbour pair is joined by several bonds of different direction: inelastic Raman weight with every bond counted (refusal or warning ok); control: J3 = 0, no such warning")
def _():
    from equipoise.lab import SpinModelSpec as S
    from equipoise.rixs_raman import compute_magnetic_raman as RA
    import numpy as np
    out = []; ok = True; j0 = float(_vtjs_rng(30).uniform(.2, .5)); pos, per = _vtjs_lat("hon", 2, 2, True, True); nn = _vtjs_nn(pos, per, 1.); n3 = _vtjs_nn(pos, per, 2.); ax = dict(x=(1, 0, 0), y=(0, 1, 0))
    for J, K, Ga, J3 in ((.7, -1., 0., 0.), (.7, -1., 0., .4), (-.4, 1.5, .3, j0)):
        b = [(*m, d[2]) for m, d in zip(_vtjs_kit(nn, J, K, Ga), nn)]+[(i, j, J3, d) for i, j, d in n3 if J3]
        for c in ("xx", "xy"):
            w = _vtjs_ram(8, b, (0, 0, 0), ax[c[0]], ax[c[1]])[1]; ok &= _vtjs_cmp(out, f"J3 = {J3:.2f}, {c}", lambda: RA(S(family="jkgamma_j3", l1=2, l2=2, bc_x="periodic", bc_y="periodic", J=J, K=K, Gamma=Ga, J3=J3), channel=c, method="exact_lanczos_ed").inelastic_static_sum_rule, w, .01*w, **dict([("told" if J3 else "quiet", "J3|image|period")]))
    return ok, "; ".join(out)

@check("V16-39", "own diagonalisation: the Raman weight of a CrystalSpinGraph needs the bond directions; for a graph without site_positions a spectrum may only come with a refusal or a warning about the positions; control: the same graphs with positions, no such warning")
def _():
    from equipoise.lattice_graph import CrystalSpinGraph as G
    from equipoise.rixs_raman import compute_magnetic_raman as RA
    import numpy as np
    out = []; ok = True; r = _vtjs_rng(31); p2 = r.uniform(0, 2, (6, 2)); pt, _ = _vtjs_lat("tri", 3, 2)
    for nm, p, b in (("triangular 3x2", pt, [(i, j, 1.) for i, j, _ in _vtjs_nn(pt, [], 1.)]), ("random graph", p2, [(i, j, float(r.uniform(.5, 1.5))) for i, j in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5), (1, 4), (2, 5))])):
        for c, eo in (("xy", (0, 1, 0)), ("xx", (1, 0, 0))):
            w = _vtjs_ram(6, [(i, j, J, p[j]-p[i]) for i, j, J in b], (0, 0, 0), (1, 0, 0), eo)[1]; g = lambda **k: G(6, [(i, j, J*np.eye(3)) for i, j, J in b], **k); f = lambda m: RA(m, channel=c, method="exact_lanczos_ed").inelastic_static_sum_rule
            free = lambda m: dataclasses.replace(m, metadata={**m.metadata, "periodic_vectors": []})  # the ends of these clusters are free; since WP64 a graph must say so if a bond is as long as the cluster
            ok &= _vtjs_cmp(out, f"{nm}, {c}, without positions", lambda: f(g()), w, .01*w, "position|geometr|direction"); ok &= _vtjs_cmp(out, "with", lambda: f(free(g(site_positions=p).to_spec())), w, .01*w, quiet="position|geometr|direction")
    return ok, "; ".join(out)

@check("V16-40", "invariance: a cluster turned by 45 degrees must show in channel B2g the intensity that the cluster shows in channel B1g (xx - yy becomes 2 xy); J1-J2 square cluster and random graph; control: Eg_1 and Eg_2")
def _():
    from equipoise.lattice_graph import CrystalSpinGraph as G
    from equipoise.rixs_raman import compute_magnetic_raman as RA
    import numpy as np
    out = []; ok = True; r = _vtjs_rng(32); c = .5**.5; R = np.array([[c, c], [-c, c]]); ps = np.array([[x, y] for x in range(3) for y in range(2)], float); p2 = r.uniform(0, 2, (6, 2))
    for nm, p, b in (("square", ps, [(i, j, 1. if d < 1.1 else .4) for i in range(6) for j in range(i+1, 6) for d in [np.linalg.norm(ps[i]-ps[j])] if d < 1.5]), ("random graph", p2, [(i, j, float(r.uniform(.5, 1.5))) for i, j in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5), (1, 4))])):
        f = lambda q, ch: RA(G(6, [(i, j, J*np.eye(3)) for i, j, J in b], site_positions=q), channel=ch, method="exact_lanczos_ed").inelastic_static_sum_rule
        ok &= _vtjs_cmp(out, f"{nm}: B1g / B2g after the turn", lambda: f(p, "B1g")/f(p@R, "B2g"), 1., 1e-3); ok &= _vtjs_cmp(out, "Eg_1 / Eg_2", lambda: f(p, "Eg_1")/f(p@R, "Eg_2"), 1., 1e-3)
    return ok, "; ".join(out)

@check("V16-41", "own diagonalisation of triangular, kagome and honeycomb blocks with missing sites in a field: ground energy and inelastic weight of the Raman spectrum, and the Kramers-Heisenberg RIXS intensity; control: the triangular block without a vacancy")
def _():
    import numpy as np
    from equipoise.lab import SpinModelSpec as S
    from equipoise.rixs_raman import compute_magnetic_raman as RA, compute_rixs_spectrum as RX
    out = []; ok = True; wl = np.linspace(-.4, 6, 65); q = [.9, -.4]; v0 = int(_vtjs_rng(13).integers(8)); ax = ((1, 0, 0), (0, 1, 0)); hz = .3
    for fam, kd, dist, l1, l2, px, vac, kw in (("triangular_2d", "tri", 1., 3, 2, False, (), dict(J=.8)), ("triangular_2d", "tri", 1., 4, 2, False, (3,), dict(J=.8)), ("kagome_2d", "kag", .5, 2, 1, False, (4,), dict(J=1.)), ("jkgamma_j3", "hon", 1., 2, 2, True, (v0,), dict(J=.5, K=-1.4, Gamma=.3))):
        pos, per = _vtjs_lat(kd, l1, l2, px); nn = _vtjs_nn(pos, per, dist); b = [(*m, d[2]) for m, d in zip(_vtjs_kit(nn, .5, -1.4, .3), nn)] if kd == "hon" else [(i, j, kw["J"], d) for i, j, d in nn]
        k = dict(family=fam, l1=l1, l2=l2, bc_x="periodic" if px else "open", bc_y="open", hz=hz, **kw); p, b = _vtjs_drop(pos, b, vac if kd == "hon" else _vtjs_at(S(**k), pos, vac)); s = S(vacancy_sites=vac, **k); e0, w = _vtjs_ram(len(p), b, (0, 0, hz), *ax); I, el = _vtjs_kh(len(p), p, [x[:3] for x in b], (0, 0, hz), q, .9, .15, *ax, wl); out.append(f"{fam}, vacancies {vac}"); o = {}
        ok &= _vtjs_cmp(out, "E0", lambda: o.setdefault("r", RA(s, channel="xy", method="exact_lanczos_ed")).ground_energy_meV, e0, 1e-6); ok &= "r" in o and _vtjs_cmp(out, "Raman weight", lambda: o["r"].inelastic_static_sum_rule, w, .01*w)
        ok &= _vtjs_cmp(out, "RIXS", lambda: np.sum(RX(s, q_vectors=[q], omega_loss_meV=wl, gamma_core_meV=.9, eta_broadening_meV=.15, method="kramers_heisenberg", eps_in=ax[0], eps_out=ax[1]).rixs_total[0, 0]), I.sum(), .02*I.sum())
    return ok, "; ".join(out)

@check("V16-42", "own diagonalisation of all S^z sectors: in a field, in the sector of the ground state, 'gap' is the distance to the lowest excited level of all sectors (gap = None ok in a field); control: ring without field")
def _():
    out = []; ok = True; r = _vtjs_rng(19); h0 = float(r.uniform(1., 3.4))
    for L, bc, J, D, h, so in ((6, "periodic", 1., 0., 0., "ed"), (6, "periodic", 1., 0., 2.5, "ed"), (5, "open", 1.2, .3, 1.9, "ed"), (4, "periodic", 1., 0., 2.2, "ed"), (6, "periodic", 1., .2, h0, "ed")):
        E = {m: _vtjs_s1(L, m, J, D, h, bc != "open") for m in range(-L, L+1)}; M = min(E, key=lambda m: E[m][0]); a = sorted(x for e in E.values() for x in e); o, _ = _vtjs_s1run(so, num_spins=L, boundary=bc, J=J, D_aniso=D, hz=h, sz_target=M); g = o.get("gap")
        ok &= abs(o["energy"]-a[0]) < 1e-3 and (abs(g-(a[1]-a[0])) < 1e-3 if g is not None else h > 0); out.append(f"{L}-{'ring' if bc != 'open' else 'chain'}, field {h:.2f}, S^z = {M}, {so}: gap {g if g is None else round(g, 5)} (exact {a[1]-a[0]:.5f})")
    return bool(ok), "; ".join(out)

@check("V16-43", "own diagonalisation: with the default sz_target = 0 the energy of a spin-1 chain in a field lies above the ground state; the result must give the ground-state energy or say that a lower sector exists or was not checked. Ring of 10 with easy-axis D (own Lanczos), "
       "open chain of 14 (exact upper bound: product of the ground states of two chains of 7); controls: ring of 6 without field, and in a field with the right sz_target, no such message")
def _():
    out = []; ok = True; D0 = -float(_vtjs_rng(21).uniform(1.8, 2.3))
    for L, D, h in ((10, D0, 2.),):
        E = {m: _vtjs_s1(L, m, 1., D, h, True)[0] for m in (0, 2, 4)}; M = min(E, key=E.get); o, t = _vtjs_s1run("ed", num_spins=L, boundary="periodic", J=1., D_aniso=D, hz=h); s = bool(re.search(_vtjs_no, t)); ok &= bool(abs(o["energy"]-E[M]) < 1e-5 or M != 0 and s); out.append(f"ring of {L}, D = {D:.2f}, field {h:g}: {o['energy']:.5f} (exact {E[M]:.5f} at S^z = {M}), {'message' if s else 'no message, '+str(o.get('gap'))}")
    b = {m: _vtjs_s1(7, m, 1., 0., 2.)[0] for m in range(1, 6)}; m = min(b, key=b.get); u = 2*b[m]+1.   # <S^z_7 S^z_8> <= 1 between the halves
    o, t = _vtjs_s1run("mps", num_spins=14, boundary="open", J=1., hz=2., chi_max=16, n_sweeps=3, compute_gap=False); s = bool(re.search(_vtjs_no, t)); ok &= bool(o["energy"] <= u or s); out.append(f"open chain of 14, field 2, mps: {o['energy']:.5f} (the ground state lies below {u:.5f}), {'message' if s else 'no message'}")
    for h, m in ((0., 0), (2.5, 3)): o, t = _vtjs_s1run("ed", num_spins=6, boundary="periodic", J=1., hz=h, sz_target=m); e = _vtjs_s1(6, m, h=h, per=True)[0]; s = re.search(_vtjs_no, t); ok &= abs(o["energy"]-e) < 1e-6 and not s; out.append(f"control, field {h:g}, S^z = {m}: {o['energy']:.5f} (exact {e:.5f}), {'message' if s else 'no message'}")
    return bool(ok), "; ".join(out)

@check("V16-44", "own diagonalisation of open spin-1 chains with large D, where no edge states exist: 'gap' is the distance to the first excited level, E(S^z = 1) - E(S^z = 0) (gap = None ok); control: ring with large D")
def _():
    out = []; ok = True; D0 = float(_vtjs_rng(20).uniform(2.5, 4.5))
    for L, bc, D, so in ((6, "periodic", 3., "ed"), (6, "open", 3., "ed"), (5, "open", D0, "ed"), (7, "open", 5., "mps")):
        E = [_vtjs_s1(L, m, 1., D, 0., bc != "open") for m in (0, 1, 2)]; ex = min(E[1][0], E[0][1])-E[0][0]; o, _ = _vtjs_s1run(so, num_spins=L, boundary=bc, J=1., D_aniso=D); g = o.get("gap")
        ok &= g is not None and abs(g-ex) < 2e-3*ex or g is None and bc == "open"; out.append(f"{L}-{'ring' if bc != 'open' else 'chain'}, D = {D:.2f}, {so}: gap {g if g is None else round(g, 5)} (exact {ex:.5f}, two-magnon energy {E[2][0]-E[0][0]:.5f})")
    return bool(ok), "; ".join(out)

@check("V16-45", "own diagonalisation of the sectors S^z = 0 to L of spin-1 rings and chains in a field: when the result names a sector as the lowest one, or says 'set sz_target = ... to get the ground state', it must be the sector of the ground state; control: ring of 6")
def _():
    out = []; ok = True; h0 = float(_vtjs_rng(22).uniform(2.2, 3.))
    for L, D, h, bc in ((6, 0., 2.5, "periodic"), (9, .2, h0, "periodic"), (9, 0., 2.5, "open")):
        E = [_vtjs_s1(L, m, 1., D, h, bc != "open")[0] for m in range(L+1)]; M = E.index(min(E)); o, t = _vtjs_s1run("ed", num_spins=L, boundary=bc, J=1., D_aniso=D, hz=h, compute_gap=False); x = o.get("lowest_sz_sector"); y = re.search(r"sz_target\s*=\s*(-?\d+) to get the ground state", t)
        ok &= bool(abs(o["energy"]-E[M]) < 1e-6 or re.search(_vtjs_no, t) and x in (None, M) and (y is None or int(y[1]) == M)); out.append(f"{'ring' if bc != 'open' else 'chain'} of {L}, field {h:.2f}: E = {o['energy']:.4f}, names S^z = {x} with E = {E[x] if x is not None else float('nan'):.4f} (ground state S^z = {M}, E = {E[M]:.4f})")
    return bool(ok), "; ".join(out)

@check("V16-46", "own diagonalisation of all S^z sectors: a scan over the field or over D with solver mps and compute_gap=False must give the ground-state energy at every point or flag the point (a message in its observables or certificate ok); control: the points without field")
def _():
    import equipoise as eq
    out = []; ok = True; h0 = float(_vtjs_rng(23).uniform(1.5, 3.))
    for L, bc, D, p, V, h in ((5, "periodic", .3, "hz", [0., 1.9, 3.3], None), (5, "open", 0., "hz", [0., h0], None), (6, "periodic", None, "D", [-.8, .4], 1.7)):
        s = eq.SpinModelSpec(family="spin1_haldane_chain", num_spins=L, boundary=bc, J=1.2, **({"D_aniso": D} if D is not None else {"hz": h})); q = eq.scan_parameter(s, p, V, solvers=("mps",), chi_max=30, compute_gap=False)["points"]; out.append(f"{L}-{'ring' if bc != 'open' else 'chain'}, {p}")
        for v, x in zip(V, q):
            d, f = (v, h) if p == "D" else (D, v); e = min(_vtjs_s1(L, m, 1.2, d, f, bc != "open")[0] for m in range(L+1)); r = list(x["runs"].values())[0]; o = r["observables"]; t = _vtjs_txt(r); m = bool(re.search(_vtjs_no, t))
            ok &= abs(o["energy"]-e) < 2e-3 or m and f > 0; out.append(f"{v:.2f}: {o['energy']:.4f} (exact {e:.4f})"+(" with a message" if m else ""))
    return bool(ok), "; ".join(out)

@check("V16-47", "own diagonalisation: the text that 'equipoise run' prints for a spin-1 chain in a field must show the ground-state energy, or say that it is not the ground state; control: no field")
def _():
    import contextlib, io
    from equipoise import cli
    out = []; ok = True; h0 = float(_vtjs_rng(24).uniform(2., 3.4))
    for L, bc, h, so in ((5, "open", 0., "ed"), (5, "open", 2.4, "ed"), (6, "periodic", h0, "ed"), (5, "periodic", 2.2, "mps")):
        e = min(_vtjs_s1(L, m, 1., 0., h, bc != "open")[0] for m in range(L+1))/L; f = io.StringIO()
        with contextlib.redirect_stdout(f), contextlib.redirect_stderr(f): cli.main(["run", "--model", "spin1_haldane_chain", "--spins", str(L), "--boundary", bc, "--J", "1", "--hz", str(h), "--solver", so])
        t = f.getvalue(); x = re.search(r"E / P\s*=\s*([-+0-9.]+)", t); x = float(x[1]) if x else float("nan"); m = re.search(r"lower (energy|sector)|not the ground state|missed|set sz_target|other (S\^z )?sector", t, re.I); ok &= abs(x-e) < 1e-3 if h == 0 else abs(x-e) < 1e-3 or bool(m); d = re.search(r"Phase diagnosis\s*=\s*(\S+)", t)
        out.append(f"{L}-{'ring' if bc != 'open' else 'chain'}, field {h:.2f}, {so}: E/P = {x:.5f} (exact {e:.5f}), phase {d[1] if d else 'not given'}, " + (f"text names it ('{m[0]}')" if m else "nothing about another sector"))
    return bool(ok), "; ".join(out)

@check("V16-48", "own diagonalisation close to the field where the ground state of a spin-1 ring changes from S^z = 0 to 1: the default MPS run in the right sector must not be called an excited state (ring of 10, 0.001 below the crossing); control: at field 1.5 the sector S^z = 0 is wrong and must be flagged")
def _():
    out = []; ok = True; g = _vtjs_s1(10, 1, per=True)[0]-_vtjs_s1(10, 0, per=True)[0]
    for L, h in ((10, g-.001), (6, 1.5)):
        e = [_vtjs_s1(L, m, 1., 0., h, True)[0] for m in (0, 1, 2)]; M = e.index(min(e)); o, t = _vtjs_s1run("mps", num_spins=L, boundary="periodic", J=1., hz=h, compute_gap=False); f = o.get("ground_state_missed") is True; ok &= f == (M != 0) or M != 0 and abs(o["energy"]-e[M]) < 1e-3
        out.append(f"ring of {L}, field {h:.4f}: mps {o['energy']:.5f}, exact E(S^z = 0, 1) = {e[0]:.5f}, {e[1]:.5f}, flagged as excited: {f}, names S^z = {o.get('lowest_sz_sector')}")
    return bool(ok), "; ".join(out)

@check("V16-49", "own full diagonalisation of every S^z sector with numpy: solver 'ed' for 7 spins 1 without a gap may take at most 40 times the CPU time of that plus 1 s, with the right energy (ring, and open chain with D)")
def _():
    out = []; ok = True
    def cpu(f): t = time.process_time(); v = f(); return v, time.process_time()-t
    for bc, D in (("periodic", 0.), ("open", .4)):
        e, a = cpu(lambda: min(_vtjs_s1(7, m, 1., D, 0., bc != "open")[0] for m in range(8))); o, b = cpu(lambda: _vtjs_s1run("ed", num_spins=7, boundary=bc, J=1., D_aniso=D, compute_gap=False)[0]["energy"])
        ok &= abs(o-e) < 1e-6 and b < 40*a+1; out.append(f"{'ring' if bc != 'open' else 'chain'}: {b:.2f} s, own diagonalisation {a:.3f} s, energy {o:.6f} (exact {e:.6f})")
    return bool(ok), "; ".join(out)

@check("V16-50", "own diagonalisation of triangular and kagome blocks with XXZ couplings given as Jx = Jy, Jz: ground energy (ed, mps), energy at 20 K (FTLM) and equal-time S(q) at 5 K (finite-temperature S(q,w)), i.e. the same model as in the spectra at T = 0 (refusal or a warning that names Jx ok); control: the same couplings given as J, Jz, no such warning")
def _():
    import numpy as np
    from equipoise.lab import SpinModelSpec as S
    from equipoise.ftlm import run_ftlm_thermodynamics as FT
    from equipoise.mps_dynamics import run_zero_t_mps_dynamical_structure_factor as SQ
    from equipoise.thermo_dynamics import run_finite_t_spin_dynamics as FD
    out = []; ok = True; w = np.linspace(-20, 20, 401); r = _vtjs_rng(7); a, b = float(r.uniform(.3, .7)), float(r.uniform(1.4, 1.9)); kT = 1e3*KB*20.
    for fam, kd, dist, l1, l2, Jx, Jz, h in (("triangular_2d", "tri", 1., 3, 2, .4, .7, 0.), ("kagome_2d", "kag", .5, 2, 1, b, a, .3)):
        pos, per = _vtjs_lat(kd, l1, l2); n = len(pos); b3 = [(i, j, np.diag([Jx, Jx, Jz])) for i, j, _ in _vtjs_nn(pos, per, dist)]; sq = _vtjs_ths(n, pos, b3, (0, 0, 0), [[1., .7]], 5.)[0]; e = np.linalg.eigvalsh(_vtjs_H(n, b3, (0, 0, h))); p = np.exp(-(e-e[0])/kT); u = float(p@e/p.sum()/n)
        for nm, c in ((f"Jx = Jy = {Jx:.2f}, Jz = {Jz:.2f}", dict(Jx=Jx, Jy=Jx, Jz=Jz)), ("control: J, Jz", dict(J=Jx, Jz=Jz))):
            s = S(family=fam, l1=l1, l2=l2, bc_x="open", bc_y="open", hz=h, **c); t = dict([("quiet" if "control" in nm else "told", r"\bJx\b")]); out.append(f"{fam}, {nm}")
            ok &= _vtjs_cmp(out, "ed", lambda: _vtjs_run("ed", s), e[0], 1e-6, **t); ok &= _vtjs_cmp(out, "mps", lambda: _vtjs_run("mps", s), e[0], 1e-4, **t)
            ok &= _vtjs_cmp(out, "u(20 K)", lambda: np.ravel(FT(s, temperatures_K=[20.]).internal_energy_per_site_meV)[0], u, .01, **t); ok &= _vtjs_cmp(out, "E0 of S(q,w)", lambda: SQ(s, q_vectors=[[0., 0.]], method="exact_lanczos_ed").ground_energy_meV, e[0], 1e-6, **t)
            ok &= _vtjs_cmp(out, "S(q) at 5 K without field", lambda: np.trapezoid(np.ravel(FD(S(family=fam, l1=l1, l2=l2, bc_x="open", bc_y="open", **c), [5.], source_sites="all", q_vectors=[[1., .7]], observable="spin", omegas_meV=w, eta_broadening_meV=.6).sqw_total), w)/2/np.pi, sq, .02*sq, **t)
    return ok, "; ".join(out)

@check("V16-51", "own diagonalisation: a scan over J, t or V on a lattice given by bond lists must not return the unscanned energy at every point: either the listed values are multiplied by, or replaced by, the scanned value (V: on every hopping bond; refusal or a warning that names the parameter ok); control: scan over U on the same fermion graph")
def _():
    import numpy as np
    from equipoise.lab import SpinModelSpec as S, scan_parameter
    out = []; ok = True; x0 = float(_vtjs_rng(18).uniform(1.3, 1.9)); V = [.4, x0]; b3 = [(0, 1, 1.), (1, 2, 1.), (2, 0, .5)]; b4 = [(0, 1, 1.), (1, 2, .8), (2, 3, 1.)]; j4 = [(0, 1, .4), (1, 2, .5), (2, 3, .4)]
    def hub(b, U, V=0.): h = np.zeros((4, 4)); g = np.eye(4)*U; [(h.__setitem__(k, -t), g.__setitem__(k, V)) for i, j, t in b for k in ((i, j), (j, i))]; return np.linalg.eigvalsh(np.kron(h, np.eye(4))+np.kron(np.eye(4), h)+np.diag(g.ravel()))[0]
    sp = lambda b: np.linalg.eigvalsh(_vtjs_H(3, b))[0]; tj = lambda t, J: _vtjs_tj(4, 2, [(i, j, x[2], y[2]) for (i, j, _), x, y in zip(b4, t, J)])[0][0]; mul = lambda b, x: [(i, j, c*x) for i, j, c in b]; put = lambda b, x: [(i, j, x) for i, j, _ in b]
    T = dict(family="tj_lattice", custom_hoppings=b4, custom_bonds=j4, n_up=1, n_down=1); H = dict(family="custom_fermion_lattice", custom_hoppings=b4, U=4., n_up=1, n_down=1)
    for nm, k, p, f in (("spin triangle", dict(family="custom_spin_lattice", custom_bonds=b3), "J", lambda x, g: sp(g(b3, x))), ("t-J graph", T, "J", lambda x, g: tj(b4, g(j4, x))), ("t-J graph", T, "t", lambda x, g: tj(g(b4, x), j4)), ("Hubbard graph", H, "t", lambda x, g: hub(g(b4, x), 4.)), ("Hubbard graph", H, "V", lambda x, g: hub(b4, 4., x)), ("control: Hubbard graph", H, "U", lambda x, g: hub(b4, x))):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: e, m = [list(q["runs"].values())[0]["observables"]["energy"] for q in scan_parameter(S(**k), p, V, solvers=("ed",), compute_gap=False)["points"]], ""
            except (ValueError, NotImplementedError) as x: e, m = None, str(x)
        t = p != "U" and any(re.search(rf"\b{p}\b", z) for z in ([m] if e is None else [str(z.message) for z in w])); a, c = ([float(f(x, g)) for x in V] for g in (mul, put))
        ok &= t or e is not None and any(max(abs(np.array(e)-z)) < 1e-6 for z in (a, c)); out.append(f"{nm}, {p} = {V[0]:.2f}, {V[1]:.2f}: " + (m[:60] if e is None else f"{e[0]:.5f}, {e[1]:.5f}") + f" (exact {a[0]:.5f}, {a[1]:.5f}" + (f" or {c[0]:.5f}, {c[1]:.5f})" if p in "Jt" else ")"))
    return bool(ok), "; ".join(out)

@check("V16-52", "own diagonalisation with every coupling that is given: a coupling the family does not support may not be dropped without a refusal or a warning that names it: Gamma, J3 and Dm of kitaev_heisenberg, J of kitaev_honeycomb, Dm of jkgamma_j3, J3 of the triangular lattice and of a chain; control: Gamma of jkgamma_j3")
def _():
    import numpy as np
    out = []; ok = True; g0 = float(_vtjs_rng(40).uniform(.3, .7)); pos, per = _vtjs_lat("hon", 3, 2, True); nn = _vtjs_nn(pos, per, 1.); pt, _ = _vtjs_lat("tri", 3, 2)
    ch = [(i, i+1, 1.) for i in range(5)], [(i, i+3, .8) for i in range(3)]; tr = [[(i, j, x) for i, j, _ in _vtjs_nn(pt, [], d)] for d, x in ((1., 1.), (2., .8))]; hc = dict(l1=3, l2=2, bc_x="periodic", bc_y="open", K=-1.)
    for fam, kw in (("jkgamma_j3", dict(Gamma=g0)), ("kitaev_heisenberg", dict(Gamma=g0)), ("kitaev_heisenberg", dict(J3=.4)), ("kitaev_heisenberg", dict(Dm=(.2, .1, .5))), ("kitaev_honeycomb", dict(J=.5)), ("jkgamma_j3", dict(Dm=(.2, .1, .5))), ("triangular_2d", dict(J3=.8)), ("heisenberg_xyz_chain", dict(J3=.8))):
        k = next(iter(kw)); D = kw.get("Dm", (0, 0, 0)); A = np.array([[0, D[2], -D[1]], [-D[2], 0, D[0]], [D[1], -D[0], 0]]); hon = fam[0] in "jk"
        b = sum(tr if fam[0] == "t" else ch, []) if not hon else [(i, j, m+A*(1 if i % 2 == 0 else -1)) for i, j, m in _vtjs_kit(nn, .5, -1., kw.get("Gamma", 0.))]+[(i, j, kw["J3"]) for i, j, _ in _vtjs_nn(pos, per, 2.) if "J3" in kw]
        n = 12 if hon else 6; v = np.random.default_rng(3).normal(size=2**n)+0j; e = _vtjs_low(lambda x: _vtjs_H(n, b, v=x), v) if hon else np.linalg.eigvalsh(_vtjs_H(n, b))[0]
        s = dict(family=fam, **({"J": .5, **hc} if hon else dict(l1=3, l2=2, bc_x="open", bc_y="open", J=1.) if fam[0] == "t" else dict(n_sites=6, bc_x="open", Jx=1., Jy=1., Jz=1.)), **{a: x for a, x in kw.items() if a != "J"}); ok &= _vtjs_cmp(out, f"{fam}, {k}", lambda: _vtjs_run("ed", s), e, 1e-5, None if fam[0] == "j" and k == "Gamma" else rf"\b{k}\b")
    return ok, "; ".join(out)

@check("V16-53", "own thermal sum over the exact levels at 6 K: the default equal-time S(q) of rings with a missing site and of a graph with unequal sites is the mean over the whole cluster (a warning about the source sites ok); control: a uniform ring")
def _():
    import numpy as np
    from equipoise.lab import SpinModelSpec as S
    from equipoise.lattice_graph import CrystalSpinGraph as G
    from equipoise.thermo_dynamics import run_finite_t_spin_dynamics as FT
    out = []; ok = True; w = np.linspace(-15, 15, 301); r = _vtjs_rng(12); v0 = int(r.integers(1, 7)); X = np.diag([1., 1., 1.4]); c = [(i, (i+1) % 8, X) for i in range(8)]; x8 = np.arange(8.)[:, None]
    gb = [(0, 1, 2.), (1, 2, .3), (2, 3, 2.), (4, 5, .4), (5, 6, 1.5), (6, 7, .2), (0, 4, .8), (3, 7, .1)]; gp = np.array([[i % 4, i//4] for i in range(8)], float); k = dict(family="heisenberg_xyz_chain", n_sites=8, Jx=1., Jy=1., Jz=1.4)
    for nm, m, p, b, qs in (("control: ring of 8", S(bc_x="periodic", **k), x8, c, [[np.pi/4], [np.pi]]), ("ring without site 3", S(bc_x="periodic", vacancy_sites=(3,), **k), *_vtjs_drop(x8, c, (3,)), [[1.3], [np.pi]]),
            (f"ring without site {v0}", S(bc_x="periodic", vacancy_sites=(v0,), **k), *_vtjs_drop(x8, c, (v0,)), [[.9]]), ("graph with unequal bonds", G(8, [(i, j, J*np.eye(3)) for i, j, J in gb], site_positions=gp).to_spec(), gp, gb, [[np.pi, 0.], [1.1, np.pi]])):
        ex = _vtjs_ths(len(p), p, b, (0, 0, 0), qs, 6.); y = {}
        for i, q in enumerate(qs):
            f = lambda: y.setdefault(0, np.trapezoid(FT(m, [6.], q_vectors=qs, observable="spin", omegas_meV=w, eta_broadening_meV=.6).sqw_total.reshape(len(qs), -1), w, axis=-1)/2/np.pi)[i]
            y.clear(); ok &= _vtjs_cmp(out, f"{nm}, q = {np.round(q, 2).tolist()}", f, ex[i], .03*ex[i], None if "control" in nm else "source")
    return ok, "S(q) " + "; ".join(out)

@check("V16-54", "geometry: every default momentum of S(q,w) on a periodic cluster is allowed by its periods, exp(i q T) = 1: kagome_36 (T = 2a + 2b and -2a + 4b, my own drawing) and hyperhoneycomb (T = l times the shift between equal sites of neighbouring cells); control: triangular bernu_12")
def _():
    import numpy as np
    from equipoise.lab import SpinModelSpec as S, KitaevHyperhoneycomb3D as K3
    from equipoise.mps_dynamics import run_zero_t_mps_dynamical_structure_factor as SQ
    h = 3**.5; out = []; ok = True; T = np.array([[3., h], [0., 2*h]]); k = dict(method="tdvp2", chi_gs=2, chi_dyn=2, gs_sweeps=1, dt_meV_inv=.5, t_max_meV_inv=.5, omegas_meV=np.linspace(0, 4, 5)); p = np.asarray(K3(2, 2, 3).positions); H = np.array([2*(p[24]-p[0]), 2*(p[12]-p[0]), 3*(p[4]-p[0])])
    for nm, s, t in (("control: bernu_12", S(family="triangular_2d", cluster_preset="bernu_12", l1=3, l2=4, J=1., bc_x="periodic", bc_y="periodic"), T), ("kagome_36", S(family="kagome_2d", cluster_preset="kagome_36", l1=3, l2=4, J=1., bc_x="periodic", bc_y="periodic"), T), ("hyperhoneycomb 2x2x3", S(family="hyperhoneycomb_3d", l1=2, l2=2, l3=3, K=-1.), H)):
        q = np.asarray(SQ(s, **k).q_vectors); n = int((abs(np.exp(1j*q@t.T)-1).max(1) < 1e-6).sum()); ok &= n == len(q) > 0; out.append(f"{nm}: {n} of {len(q)} momenta allowed")
    return ok, "; ".join(out)

@check("V16-55", "own thermal sum over the exact levels: the equal-time S(q) (integral of S(q,w) over w, divided by 2 pi) of honeycomb blocks with missing sites at 10 K, three families, averaged over all sites (source_sites = 'all'); control: the same without vacancies")
def _():
    import numpy as np
    from equipoise.lab import SpinModelSpec as S
    from equipoise.thermo_dynamics import run_finite_t_spin_dynamics as FT
    out = []; ok = True; q = [.8, -.5]; w = np.linspace(-20, 20, 401); pos, per = _vtjs_lat("hon", 2, 2, True); v0 = int(_vtjs_rng(10).integers(8))
    for fam, J, K, Ga, vac in (("kitaev_honeycomb", 0., -1.4, 0., (1,)), ("kitaev_heisenberg", .5, -1.4, 0., (0, 5)), ("jkgamma_j3", .5, -1.4, .3, (v0,)), ("jkgamma_j3", .5, -1.4, .3, ())):
        p, b = _vtjs_drop(pos, _vtjs_kit(_vtjs_nn(pos, per, 1.), J, K, Ga), vac); ex = _vtjs_ths(len(p), p, b, (0, 0, 0), [q], 10.)[0]
        s = S(family=fam, l1=2, l2=2, bc_x="periodic", bc_y="open", vacancy_sites=vac, K=K, **(dict(J=J) if J else {}), **(dict(Gamma=Ga) if Ga else {}))
        ok &= _vtjs_cmp(out, f"{fam}, vacancies {vac}", lambda: np.trapezoid(np.ravel(FT(s, [10.], source_sites="all", q_vectors=[q], observable="spin", omegas_meV=w, eta_broadening_meV=.6).sqw_total), w)/2/np.pi, ex, .02*ex)
    return ok, "S(q) " + "; ".join(out)

@check("V16-56", "own Kramers-Heisenberg sum over the spins that are present: RIXS of a CrystalSpinGraph with vacancy_sites (inelastic spectrum summed over energy, and elastic line), couplings J, D and a field; control: the same graph without a vacancy")
def _():
    import numpy as np
    from equipoise.lattice_graph import CrystalSpinGraph as G
    from equipoise.rixs_raman import compute_rixs_spectrum as RX
    out = []; ok = True; r = _vtjs_rng(9); wl = np.linspace(-.4, 6, 65); q = [.9, -.2]; h = (.3, .8, -.5)
    pos = np.array([[0., 0.], [1.1, .2], [2., 1.], [1.3, 2.1], [.2, 1.9], [-.7, .8]]); M = lambda: np.eye(3)*r.uniform(.5, 1.2)+(lambda d: np.array([[0, d[2], -d[1]], [-d[2], 0, d[0]], [d[1], -d[0], 0]]))(r.uniform(-.4, .4, 3))
    b = [(i, j, M()) for i, j in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (1, 4))]
    for vac in ((), (2,), (0, 3), (int(r.integers(6)),)):
        p, c = _vtjs_drop(pos, b, vac); I, el = _vtjs_kh(len(p), p, c, h, q, .9, .15, (1, .2, 0), (.4, 1, .3), wl, .4)
        f = RX(G(6, b, site_positions=pos, B_field=h, vacancy_sites=vac), q_vectors=[q], omega_loss_meV=wl, omega_in_meV=.4, eps_in=(1, .2, 0), eps_out=(.4, 1, .3), gamma_core_meV=.9, eta_broadening_meV=.15, method="kramers_heisenberg")
        out.append(f"vacancies {vac}"); ok &= _vtjs_cmp(out, "inelastic", lambda: np.sum(f.rixs_total[0, 0]), I.sum(), .02*I.sum()); ok &= _vtjs_cmp(out, "elastic", lambda: f.elastic_intensity[0, 0], el, .02*el)
    return ok, "; ".join(out)

@check("V16-57", "invariance: a ferromagnet has many degenerate ground states (36 for two and 80 for three separate chains in 10 spins), and their average is isotropic, so the spin-flip RIXS intensity is the same for the polarisation vector eps_out* x eps_in along x, y and z "
       "(a warning that the average is incomplete ok); control: ring of 10 spins, 11 ground states, no such warning")
def _():
    import numpy as np
    from equipoise.lattice_graph import CrystalSpinGraph as G
    from equipoise.rixs_raman import compute_rixs_spectrum as RX
    out = []; ok = True; ax = np.eye(3); J2 = float(_vtjs_rng(11).uniform(.8, 1.2)); ch = lambda *k: [(i, i+1, 1. if i < 5 else J2) for i in range(9) if i not in k]
    for nm, n, b in (("control: ring of 10", 10, [(i, (i+1) % 10, 1.) for i in range(10)]), ("two chains of 5", 10, ch(4)), ("chains of 4, 3 and 3", 10, ch(3, 6))):
        g = G(n, [(i, j, -J*np.eye(3)) for i, j, J in b], site_positions=np.c_[np.arange(n)*1., np.zeros(n)]); v = []
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            for a in (0, 1): v.append(float(RX(g, q_vectors=[[np.pi, 0.]], omega_loss_meV=np.linspace(0, 5, 51), gamma_core_meV=12., method="kramers_heisenberg", eps_in=ax[(a+1) % 3], eps_out=ax[(a+2) % 3], seed=1).rixs_spin_flip[0, 0].max()))
        d = max(v)/min(v)-1 if min(v) > 0 else 9.; t = any(re.search("incomplete|not complete|truncat|at least|more than|limit", str(m.message), re.I) for m in w); ok &= bool(d < .005 and not t or t and nm[:3] != "con")
        out.append(f"{nm}: {v[0]:.6f}, {v[1]:.6f} for the polarisation vector along x, y, difference {100*d:.1f} % (exact 0)" + (" with a warning" if t else ""))
    return bool(ok), "; ".join(out)

@check("V16-58", "own Kramers-Heisenberg sum averaged over all degenerate ground states: spin-flip RIXS from method ucl_ed at a core-hole width of 80 meV, spectrum summed over the energy loss, without the elastic line (warning about the degeneracy ok); control: open chain of 6 with a single ground state, no such warning")
def _():
    import numpy as np
    from equipoise.lab import SpinModelSpec as S
    from equipoise.rixs_raman import compute_rixs_spectrum as RX
    out = []; ok = True; wl = np.linspace(-1, 7, 321); q0 = float(_vtjs_rng(35).uniform(.6, 1.4)); pos, per = _vtjs_lat("hon", 2, 2, True, True); ch = lambda n, J, p="open": S(family="heisenberg_xyz_chain", n_sites=n, bc_x=p, Jx=J, Jy=J, Jz=J); lin = lambda n: np.arange(n*1.)[:, None]
    for nm, s, n, p, b, q in (("control: chain of 6", ch(6, 1.), 6, lin(6), [(i, i+1, 1.) for i in range(5)], [q0]), ("ferromagnetic chain of 6", ch(6, -1.), 6, lin(6), [(i, i+1, -1.) for i in range(5)], [q0]), ("Kitaev-Heisenberg 2x2, J = 1, K = -2", S(family="jkgamma_j3", l1=2, l2=2, bc_x="periodic", bc_y="periodic", J=1., K=-2.), 8, pos, _vtjs_kit(_vtjs_nn(pos, per, 1.), 1., -2.), [3.628, 0.])):
        I = _vtjs_kh(n, p, b, (0, 0, 0), q, 80., .1, (1, 0, 0), (0, 1, 0), wl)[0].sum()*6400; tol = .03*I+.002*n
        ok &= _vtjs_cmp(out, nm, lambda: 6400*np.sum(RX(s, q_vectors=[q], omega_loss_meV=wl, gamma_core_meV=80., eta_broadening_meV=.1, method="ucl_ed").rixs_spin_flip[0, 0]), I, tol, **dict([("quiet" if "control" in nm else "told", "degenera")]))
    return ok, "; ".join(out)

@check("V16-59", "own Kramers-Heisenberg sum: elastic line of method ucl_ed in a magnetic field at a core-hole width of 80 meV, with the magnetic part and its interference with the spin-conserving part, at +q and -q (warning ok); controls: ucl_ed without a field, no such warning, and method kramers_heisenberg")
def _():
    import numpy as np
    from equipoise.lab import SpinModelSpec as S
    from equipoise.rixs_raman import compute_rixs_spectrum as RX
    out = []; ok = True; r = _vtjs_rng(36); h1 = tuple(float(x) for x in r.uniform(.3, .8, 3)); wl = np.linspace(-1, 7, 41)
    for nm, n, per, D, h, qs, ei, eo, me in (("ring of 6, saturated by a field, x to y", 6, True, (0, 0, 0), (0., 0., 5.), [0.], (1, 0, 0), (0, 1, 0), "ucl_ed"), ("DM chain of 6", 6, False, (.3, -.2, .6), (.4, .1, .5), [1.1, -1.1], (1, 0, 0), (1, 1, 0), "ucl_ed"), ("DM chain of 5", 5, False, (.3, -.2, .6), h1, [.8, -.8], (1, 0, 0), (1, 1, 0), "ucl_ed"), ("control: chain of 6 without field", 6, False, (0, 0, 0), (0, 0, 0), [1.1], (1, 0, 0), (1, 1, 0), "ucl_ed"), ("control: DM chain of 6", 6, False, (.3, -.2, .6), (.4, .1, .5), [1.1], (1, 0, 0), (1, 1, 0), "kramers_heisenberg")):
        M = np.eye(3)+np.array([[0, D[2], -D[1]], [-D[2], 0, D[0]], [D[1], -D[0], 0]]); b = [(i, (i+1) % n, M) for i in range(n if per else n-1)]; s = S(family="heisenberg_xyz_chain", n_sites=n, bc_x="periodic" if per else "open", Jx=1., Jy=1., Jz=1., B_cubic=h, **(dict(Dm=D) if any(D) else {}))
        for q in qs: el = 6400*_vtjs_kh(n, np.arange(n*1.)[:, None], b, h, [q], 80., .1, ei, eo, wl)[1]; ok &= _vtjs_cmp(out, f"{nm}, q = {q:g}, {me}", lambda: 6400*RX(s, q_vectors=[[q]], omega_loss_meV=wl, gamma_core_meV=80., eta_broadening_meV=.1, method=me, eps_in=ei, eps_out=eo).elastic_intensity[0, 0], el, .02*el, **dict([("quiet" if "control" in nm else "told", "elastic|interference")]))
    return ok, "elastic weight x width^2: " + "; ".join(out)

@check("V16-60", "own Kramers-Heisenberg sum and own S(q,w) with Lorentzians of half width eta: the peak height of the spin-flip RIXS line (method ucl_camps_chebyshev) and of S(q,w) (method chebyshev_mps) follows eta_broadening_meV; the height itself within 90 % (another line shape of the same width changes it by up to 60 %), "
       "the ratio of the heights for two values of eta within 30 % (warning that eta is not used ok); controls: methods ucl_ed and exact_lanczos_ed within 5 %")
def _():
    import numpy as np
    from equipoise.lab import SpinModelSpec as S
    from equipoise.rixs_raman import compute_rixs_spectrum as RX
    from equipoise.mps_dynamics import run_zero_t_mps_dynamical_structure_factor as SQ
    out = []; ok = True; wl = np.linspace(0, 6, 121); e0 = float(_vtjs_rng(37).uniform(.9, 1.2)); told = r"\beta_broad|\beta\b|broaden|resolution|line ?width"
    for n, per, J, q in ((8, True, 1., np.pi), (6, False, 1.4, 2.2)):
        s = S(family="heisenberg_xyz_chain", n_sites=n, bc_x="periodic" if per else "open", Jx=J, Jy=J, Jz=J); b = [(i, (i+1) % n, J) for i in range(n if per else n-1)]; X = _vtjs_S(2)
        e, v = np.linalg.eigh(_vtjs_H(n, b)); a = sum(abs(v.conj().T@sum(np.exp(1j*q*i)*_vtjs_one(O, i, v[:, 0].astype(complex)) for i in range(n)))**2 for O in X)/n; out.append(f"{'ring' if per else 'chain'} of {n}")
        kh = lambda eta: 1e4*_vtjs_kh(n, np.arange(n*1.)[:, None], b, (0, 0, 0), [q], 100., eta, (1, 0, 0), (0, 1, 0), wl)[0].max(); sq = lambda eta: max((a[1:]*eta/np.pi/((w-e[1:]+e[0])**2+eta**2)).sum() for w in wl)
        rx = lambda eta, me: 1e4*RX(s, q_vectors=[[q]], omega_loss_meV=wl, gamma_core_meV=100., eta_broadening_meV=eta, method=me).rixs_spin_flip[0, 0].max(); dy = lambda eta, me: np.max(SQ(s, q_vectors=[[q]], omegas_meV=wl, eta_broadening_meV=eta, method=me).sqw_total)
        for nm, f, g, m0, m1 in (("RIXS x width^2", rx, kh, "ucl_ed", "ucl_camps_chebyshev"), ("S(q,w)", dy, sq, "exact_lanczos_ed", "chebyshev_mps")):
            x, y = g(.5), g(e0); ok &= _vtjs_cmp(out, f"{nm}, control {m0}, eta = 0.50", lambda: f(.5, m0), x, .05*x); ok &= _vtjs_cmp(out, f"{m1}, eta = 0.50", lambda: f(.5, m1), x, .9*x, told); ok &= _vtjs_cmp(out, f"height for 0.50 / height for {e0:.2f}", lambda: f(.5, m1)/f(e0, m1), x/y, .3*x/y, told)
    return ok, "peak height, " + "; ".join(out)

@check("V16-61", "invariance: the spin-conserving RIXS intensity does not change when the same model is written in rotated spin axes (exchange matrices R M R^T), with core_hole_potential_meV; XXZ, Kitaev-type and random symmetric exchange on a ring of 6 spins; for the isotropic exchange J the core hole changes the bonds of its site by the factor -U/J, own Kramers-Heisenberg sum; control: without core_hole_potential_meV")
def _():
    import numpy as np
    from equipoise.lattice_graph import CrystalSpinGraph as G
    from equipoise.rixs_raman import compute_rixs_spectrum as RX
    out = []; ok = True; r = _vtjs_rng(17); Q, _ = np.linalg.qr(r.normal(size=(3, 3))); A = r.normal(size=(3, 3)); A = np.eye(3)+.25*(A+A.T); q0 = np.array([.5, .7, -.3]); a = np.linalg.norm(q0); K = np.cross(np.eye(3), q0/a).T; R0 = np.eye(3)+math.sin(a)*K+(1-math.cos(a))*K@K
    def I(M, U): k = {} if U is None else dict(core_hole_potential_meV=U); return float(RX(G(6, [(i, (i+1) % 6, M) for i in range(6)], site_positions=np.c_[np.arange(6.), np.zeros(6)]), q_vectors=[[1., 0]], omega_loss_meV=np.linspace(-.4, 6, 65), gamma_core_meV=2., eta_broadening_meV=.15, method="kramers_heisenberg", eps_in=(1, 0, 0), eps_out=(1, 0, 0), **k).rixs_spin_conserving[0, 0].sum())
    for nm, M, R, U in (("XXZ", np.diag([1, 1, .4]), R0, 1.5), ("J = 0.2, K = 1", np.diag([.2, .2, 1.2]), R0, 1.5), ("random exchange, random axes", A, Q, 2.), ("control: no potential", np.diag([1, 1, .4]), R0, None)): ok &= _vtjs_cmp(out, nm, lambda: I(R@M@R.T, U)/I(M, U), 1., .02)
    for J, U in ((1.7, 1.5), (.6, .5)): x = _vtjs_kh(6, np.arange(6.)[:, None], [(i, (i+1) % 6, J) for i in range(6)], (0, 0, 0), [1.], 2., .15, (1, 0, 0), (1, 0, 0), np.linspace(-.4, 6, 65), al=-U/J)[0].sum(); ok &= _vtjs_cmp(out, f"isotropic, J = {J}: intensity / own value", lambda: I(J*np.eye(3), U)/x, 1., .02)
    return ok, "intensity in rotated axes / intensity: " + "; ".join(out)

@check("V16-62", "definition: energy per spin = own exact energy divided by the number of spins that are present, for every solver; compare_solvers must report no error between solvers that give the same energy (triangular and kagome blocks and a honeycomb block with missing sites); control: no vacancy")
def _():
    import numpy as np
    from equipoise.lab import SpinModelSpec as S, compare_solvers
    out = []; ok = True; r = _vtjs_rng(14); v0 = int(r.integers(9))
    def find(o, key):
        if isinstance(o, dict):
            if key in o: return o[key]
            for v in o.values():
                x = find(v, key)
                if x is not None: return x
    for fam, kd, dist, l1, l2, vac, kw in (("triangular_2d", "tri", 1., 3, 2, (), dict(J=1.)), ("triangular_2d", "tri", 1., 3, 3, (v0,), dict(J=1.)), ("kagome_2d", "kag", .5, 2, 1, (4,), dict(J=1.)), ("kitaev_heisenberg", "hon", 1., 2, 2, (5,), dict(J=.4, K=-1.))):
        pos, _ = _vtjs_lat(kd, l1, l2); nn = _vtjs_nn(pos, [], dist); k = dict(family=fam, l1=l1, l2=l2, bc_x="open", bc_y="open", **kw); p, b = _vtjs_drop(pos, _vtjs_kit(nn, .4, -1.) if kd == "hon" else [(i, j, 1.) for i, j, _ in nn], vac if kd == "hon" else _vtjs_at(S(**k), pos, vac)); ex = np.linalg.eigvalsh(_vtjs_H(len(p), b))[0]/len(p)
        c = compare_solvers(S(vacancy_sites=vac, **k), solvers=("ed", "mps")); c = find(c, "per_solver") or c["comparison"]; out.append(f"{fam}, vacancies {vac}")
        for so in ("ed", "mps"): ok &= _vtjs_cmp(out, so, lambda: c[so]["energy_per_spin"], ex, 1e-3)
        ok &= _vtjs_cmp(out, "reported error of mps", lambda: c["mps"]["abs_energy_error_per_spin"], 0., 1e-3)
    return ok, "energy per spin, " + "; ".join(out)

@check("V16-63", "negative control: compare_raman_solvers gets a CAMPS spectrum that is mirrored on the frequency axis (same weight, same moments of even order). all_consistent = True is wrong then, and it is also wrong when lineshape_compared is False; pairs exact_lehmann and free_majorana with camps_chebyshev; control: exact_lanczos_ed with the correct spectrum")
def _():
    import numpy as np, equipoise.rixs_raman as R
    from equipoise.lab import SpinModelSpec as S
    out = []; ok = True; f = R.compute_magnetic_raman; J0 = float(_vtjs_rng(15).uniform(.3, .6))
    def bad(m, **k):
        r = f(m, **k)
        if k.get("method") == "camps_chebyshev": r.raman_intensity_per_meV = np.asarray(r.raman_intensity_per_meV)[::-1].copy(); c = np.array(r.chebyshev_moments); c[1::2] *= -1; r.chebyshev_moments = c
        return r
    jk = S(family="jkgamma_j3", l1=2, l2=2, bc_x="periodic", bc_y="open", J=J0, K=-1.5, Gamma=.3); ki = S(family="kitaev_honeycomb", l1=2, l2=2, bc_x="periodic", bc_y="periodic", K=-1.)
    for nm, s, m, g in (("J-K-Gamma, exact_lehmann, mirrored", jk, "exact_lehmann", bad), ("J-K-Gamma, exact_lehmann, correct", jk, "exact_lehmann", f), ("Kitaev, free_majorana, mirrored", ki, "free_majorana", bad), ("control: exact_lanczos_ed, mirrored", jk, "exact_lanczos_ed", bad), ("control: exact_lanczos_ed, correct", jk, "exact_lanczos_ed", f)):
        try: R.compute_magnetic_raman = g; c = R.compare_raman_solvers(s, methods=(m, "camps_chebyshev"), channel="xy")
        except ValueError as e: out.append(f"{nm}: refused ({str(e)[:60]})"); ok &= "control" not in nm; continue
        finally: R.compute_magnetic_raman = f
        v, l = c["all_consistent"], c["lineshape_compared"]; ok &= (v is not True and v is not np.True_) if g is bad else bool(v) if "control" in nm else (not v or bool(l)); out.append(f"{nm}: all_consistent {v}, line shape compared {l}")
    return bool(ok), "; ".join(out)

@check("V16-64", "negative control for the cross-check suite purification_2d_rcm_and_tj: the purification results are replaced by exact ones, and only the pair correlation of the t-J ladder with 2 holes is wrong by 20 or 30 %, more than the stated limit of 8 %: the suite must not pass; control: without an error it passes")
def _():
    import dataclasses, types, numpy as np, equipoise.purification as PU, equipoise.tj_model as TM, equipoise.cross_check as C
    from equipoise.ftlm import run_ftlm_thermodynamics as FL
    out = []; ok = True; f, g = TM.run_tj_thermodynamics, PU.run_purification_thermodynamics; x0 = 1+float(_vtjs_rng(43).uniform(.15, .3))
    def pu(s, T, **k): r = FL(s, T, method="exact_full", compute_susceptibility=True); return types.SimpleNamespace(**{**vars(r), "used_rcm_ordering": True, "mpo_bond_dim_raw": 9, "mpo_bond_dim_compressed": 4})
    def tj(x):
        def h(m, T, **k):
            if k.get("method") != "purification": return f(m, T, **k)
            r = f(m, T, method="exact_gibbs", ensemble="canonical_n"); w = m.n_holes == 2; n = (m.n_up+m.n_down)/m.n_sites
            return dataclasses.replace(r, electron_density_per_site=np.full(len(T), n), used_rcm_ordering=True, mpo_bond_dim_raw=20, mpo_bond_dim_compressed=10, **(dict(pair_intralayer_perp_conn=np.asarray(r.pair_intralayer_perp_conn)*x) if w else {}))
        return h
    for x in (1., .8, 1.3, x0):
        try: TM.run_tj_thermodynamics, PU.run_purification_thermodynamics = tj(x), pu; i = C.verify_cross_methods(suites="purification_2d_rcm_and_tj").items[0]
        finally: TM.run_tj_thermodynamics, PU.run_purification_thermodynamics = f, g
        e = [c.measured for c in i.checks if "2hole" in c.name and "pair" in c.name]; ok &= bool(i.passed) == (x == 1.); out.append(f"factor {x:.2f}: passed {i.passed}, reported relative error {max(e) if e else float('nan'):.4f} (exact {abs(x-1):.4f})")
    return ok, "; ".join(out)

@check("V16-65", "scaling law: with all couplings and eta_broadening_meV multiplied by x the spectrum keeps its shape in w/J, so line width/J and integral/S(q) do not depend on J (S(q) from my own diagonalisation; widths compared with the same call at J = 1): S(q,w) with the default method and Raman with camps_chebyshev, eta = 0.15 J, J = 0.004 and 0.001 meV")
def _():
    import numpy as np
    from equipoise.lab import SpinModelSpec as S
    from equipoise.mps_dynamics import run_zero_t_mps_dynamical_structure_factor as SQ
    from equipoise.rixs_raman import compute_magnetic_raman as RA
    out = []; ok = True; r = _vtjs_rng(16); q = [2.2, float(r.uniform(.5, 1.))]; pos, _ = _vtjs_lat("tri", 3, 2); nn = _vtjs_nn(pos, [], 1.); ex = _vtjs_ths(6, pos, [(i, j, np.diag([1., 1., .5])) for i, j, _ in nn], (0, 0, 0), [q], 0)[0]; x = np.linspace(-1, 6, 1401)
    def width(y): k = np.nonzero(y > y.max()/2)[0]; return x[k[-1]]-x[k[0]]
    ref = {}
    for J in (1., .004, .001):
        s = S(family="triangular_2d", l1=3, l2=2, bc_x="open", bc_y="open", J=J, Jz=.5*J); out.append(f"J = {J:g} meV")
        d = SQ(s, q_vectors=[q]); a = np.trapezoid(d.sqw_total[0], d.omegas_meV); b = width(np.asarray(SQ(s, q_vectors=[q], omegas_meV=J*x, eta_broadening_meV=.15*J).sqw_total[0])); c = width(np.asarray(RA(s, channel="xy", method="camps_chebyshev", omegas_meV=J*x, eta_broadening_meV=.15*J).raman_intensity_per_meV)); ref.setdefault("b", b); ref.setdefault("c", c)
        for nm, v, e, t in (("integral of S(q,w)", a, ex, .03*ex), ("width of S(q,w)/J", b, ref["b"], .1*ref["b"]), ("width of Raman/J", c, ref["c"], .1*ref["c"])): ok &= _vtjs_cmp(out, nm, lambda: v, e, t)
    return ok, "; ".join(out)

@check("V16-66", "own diagonalisation: S(q) of clusters with degenerate ground states is the mean over all ground states (with or without the elastic part); exact_lanczos_ed must give it or say that the ground state is degenerate: rings of 7, 9 and 11, random open chain of 7; control: ring of 8, no such warning")
def _():
    from equipoise.lattice_graph import CrystalSpinGraph as G
    from equipoise.lab import SpinModelSpec as S
    from equipoise.mps_dynamics import run_zero_t_mps_dynamical_structure_factor as SQ
    import numpy as np
    out = []; ok = True; r = _vtjs_rng(34); J = r.uniform(.6, 1.4, 6)
    for nm, n, b in (("control: ring of 8", 8, None), ("ring of 7", 7, None), ("ring of 9", 9, None), ("random chain of 7", 7, [(i, i+1, J[i]) for i in range(6)])):
        s = S(family="heisenberg_xyz_chain", n_sites=n, bc_x="periodic", Jx=1., Jy=1., Jz=1.) if b is None else G(n, [(i, j, x*np.eye(3)) for i, j, x in b], site_positions=np.arange(n*1.)[:, None]*np.array([[1., 0]])); b = b or [(i, (i+1) % n, 1.) for i in range(n)]; q = 2*np.pi*(n//2)/n
        e, v = np.linalg.eigh(_vtjs_H(n, b)); g = e-e[0] < 1e-8; w = np.array([(abs(v.conj().T@sum(np.exp(1j*q*i)*_vtjs_one(O, i, v[:, g].astype(complex)) for i in range(n)))**2).sum(1) for O in _vtjs_S(2)]).sum(0)/g.sum()/n; ex = w.sum(), w[~g].sum()
        with warnings.catch_warnings(record=True) as W: warnings.simplefilter("always"); x = float(SQ(s, q_vectors=[[q] if s.__class__.__name__ != "CrystalSpinGraph" else [q, 0.]], method="exact_lanczos_ed").static_sq_total[0])
        t = any("degenera" in str(m.message).lower() for m in W); ok &= t if "control" not in nm and t else min(abs(x/y-1) for y in ex) < .005 and not t; out.append(f"{nm} ({int(g.sum())} ground states): {x:.4f} (exact {ex[0]:.4f}, inelastic part {ex[1]:.4f})"+(" with a warning" if t else ""))
    n = 11; q = 2*np.pi*5/n; K = np.array([c for c in range(2**n) if bin(c).count("1") == 5]); z = .5-(K[:, None] >> np.arange(n) & 1); H = np.zeros((len(K),)*2)   # 11 spins: sector S^z = 1/2, sum over x, y, z = 3 times z for total spin 1/2
    for i in range(n): j = (i+1) % n; k = np.nonzero(z[:, i] != z[:, j])[0]; H[np.searchsorted(K, K[k] ^ (1 << i) ^ (1 << j)), k] += .5; H += np.diag(z[:, i]*z[:, j])
    e, v = np.linalg.eigh(H); v = v[:, e-e[0] < 1e-8]; m = v.T@((z@np.exp(1j*q*np.arange(n)))[:, None]*v); ex = 3/n*(abs(z@np.exp(1j*q*np.arange(n)))**2@v**2).mean(), 3/n*(abs(m)**2).sum()/v.shape[1]; ex = ex[0], ex[0]-ex[1]
    for sd in (1, 2):
        with warnings.catch_warnings(record=True) as W: warnings.simplefilter("always"); x = float(SQ(S(family="heisenberg_xyz_chain", n_sites=n, bc_x="periodic", Jx=1., Jy=1., Jz=1.), q_vectors=[[q]], method="exact_lanczos_ed", seed=sd).static_sq_total[0])
        t = any("degenera" in str(m.message).lower() for m in W); ok &= t or min(abs(x/y-1) for y in ex) < .005; out.append(f"ring of 11 ({2*v.shape[1]} ground states), seed {sd}: {x:.4f} (exact {ex[0]:.4f}, inelastic part {ex[1]:.4f})"+(" with a warning" if t else ""))
    return bool(ok), "; ".join(out)

@check("V16-67", "meaningless or misread input must be refused with a ValueError, or give NaN; it may not give a finite number: misspelt boundary of TJLatticeModel (the energy of my own ring is another one), unknown solver name in compute_tj_pair_binding, temperature NaN (t-J, METTS), negative broadening and unknown window name of S(q,w), negative core-hole width; a flat list [qx, qy] on a 2D lattice is one momentum (refusal ok); control: the correct spelling gives my own ring energy")
def _():
    import numpy as np
    from equipoise.lab import SpinModelSpec as S
    from equipoise.tj_model import TJLatticeModel as M, compute_tj_pair_binding as PB, run_tj_thermodynamics as TH
    from equipoise.mps_dynamics import run_zero_t_mps_dynamical_structure_factor as SQ
    from equipoise.rixs_raman import compute_rixs_spectrum as RX
    from equipoise.metts import run_metts_thermodynamics as ME
    out = []; ok = True; J = float(_vtjs_rng(44).uniform(.3, .9)); w = np.linspace(0, 3, 31); tri = S(family="triangular_2d", l1=2, l2=2, bc_x="open", bc_y="open", J=1.)
    E = lambda **k: M(J=J, n_holes=2, **k).exact_sector_ed()["energy"]; ex = lambda b: float(_vtjs_tj(5 if b is r5 else 6, 3 if b is r5 else 4, [(i, j, 1., J) for i, j, _ in b])[0][0]); r5, r6 = _vtjs_grid(5, px=True), _vtjs_grid(2, 3, py=True)
    ok &= _vtjs_cmp(out, "control: ring of 5", lambda: E(lx=5, ly=1, bc_x="periodic"), ex(r5)); ok &= _vtjs_cmp(out, "control: 2x3 tube", lambda: E(lx=2, ly=3, bc_x="open", bc_y="periodic"), ex(r6))
    for nm, f in (("bc_x='peridoic', ring of 5: energy", lambda: E(lx=5, ly=1, bc_x="peridoic")), ("bc_y='perodic', 2x3: energy", lambda: E(lx=2, ly=3, bc_x="open", bc_y="perodic")), ("solver='foo': pair binding", lambda: PB(M(lx=4, ly=1, bc_x="open", J=J), solver="foo")["pair_binding_energy"]),
                  ("T = NaN: entropy", lambda: np.ravel(TH(M(lx=4, ly=1, bc_x="open", J=J, n_holes=1), [float("nan")], ensemble="canonical_n").entropy_J_per_mol_K)[0]), ("T = NaN, METTS: energy", lambda: ME(tri, [float("nan")], n_samples=4, compute_susceptibility=False).internal_energy_per_site_meV[0]),
                  ("tdvp_window='foo': maximum of S(q,w)", lambda: np.max(SQ(tri, q_vectors=[[1., .7]], omegas_meV=w, method="tdvp2", tdvp_window="foo", dt_meV_inv=.2, t_max_meV_inv=1.).sqw_total)), ("eta = -0.3 meV: maximum of S(q,w)", lambda: np.max(SQ(tri, q_vectors=[[1., .7]], omegas_meV=w, eta_broadening_meV=-.3, method="exact_lanczos_ed").sqw_total)),
                  ("core-hole width -3 meV: maximum of RIXS", lambda: np.max(RX(tri, omega_in_meV=[0.], omega_loss_meV=w, q_vectors=[[1., .7]], gamma_core_meV=-3., method="kramers_heisenberg").rixs_total_per_meV))):
        try: v = float(f()); ok &= math.isnan(v); out.append(f"{nm} {v:.5g}")
        except ValueError as e: ok &= "zero-size" not in str(e); out.append(f"{nm}: refused ({str(e)[:50]}...)")
        except Exception as e: ok = False; out.append(f"{nm}: {type(e).__name__}: {str(e)[:60]}")
    for nm, f in (("S(q,w)", lambda: SQ(tri, q_vectors=[1., .7], omegas_meV=w, method="exact_lanczos_ed")), ("RIXS", lambda: RX(tri, omega_in_meV=[0.], omega_loss_meV=w, q_vectors=[1., .7], gamma_core_meV=3., method="kramers_heisenberg"))):
        try: q = np.asarray(f().q_vectors, float); ok &= q.shape[0] == 1 and np.allclose(q[0][:2], [1., .7]); out.append(f"{nm}, q = [1, 0.7]: {len(q)} momenta {q.round(2).tolist()} (exact 1)")
        except ValueError as e: out.append(f"{nm}, q = [1, 0.7]: refused ({str(e)[:50]}...)")
    return bool(ok), "; ".join(out)

@check("V16-68", "a susceptibility that was not computed (compute_susceptibility=False) may not be returned as the number 0: None, NaN or the right value, for purification and METTS of a spin chain and of a t-J chain; control: with True the purification gives my own value from <M^2>")
def _():
    import numpy as np
    from equipoise.lab import SpinModelSpec as S
    from equipoise.purification import run_purification_thermodynamics as PU
    from equipoise.metts import run_metts_thermodynamics as MT
    out = []; ok = True; T = float(_vtjs_rng(45).uniform(8, 20)); kT = 1e3*KB*T
    for nm, m, e, M2, n in (("spin chain of 4", S(family="heisenberg_xyz_chain", n_sites=4, bc_x="open", Jx=1., Jy=1., Jz=1.), *_vtjs_chi0(4), 4), ("t-J chain of 3", S(family="tj_lattice", l1=3, l2=1, bc_x="open", J=.5), *_vtjs_chi0(3, .5), 3)):
        p = np.exp(-(e-e.min())/kT); x = .3751468*4*float(p@M2/p.sum())/T/n
        for a, f, c in (("purification, control", PU, True), ("purification", PU, False), ("METTS", MT, False)):
            v = getattr(f(m, [T], compute_susceptibility=c, **(dict(n_samples=4) if f is MT else {})), "chi_iso_emu_per_mol", None); v = float("nan") if v is None or np.ravel(v)[0] is None else float(np.ravel(v)[0])
            ok &= abs(v/x-1) < (.02 if f is PU else .5) or (math.isnan(v) and not c); out.append(f"chi of the {nm} at {T:.1f} K, {a}: {v:.5f} (exact {x:.5f})")
    return bool(ok), "; ".join(out)

@check("V16-69", "closed formula: energy and gap of open XX chains (Jx = Jy = J, Jz = 0) in a field from free fermions with the levels J cos(pi k/(n+1)) - h: 19 spins with default options, as a chain or as a ring of 20 with one missing site (the same open chain), solver 'ed' or 'auto' (the seed chooses); control: 12 spins "
       "(only chains with more than 18 spins fail; the check may take about 1 minute once the crash is repaired)")
def _():
    import numpy as np
    from equipoise.lab import SpinModelSpec as S, run_experiment
    out = []; ok = True; r = _vtjs_rng(8); J0 = float(r.uniform(.6, 1.4)); v = int(r.integers(20)); so = str(r.choice(["ed", "auto"]))
    big = ("chain of 19", dict(n_sites=19, bc_x="open")) if r.random() < .5 else (f"ring of 20 without site {v}", dict(n_sites=20, bc_x="periodic", vacancy_sites=(v,)))
    for nm, so, n, J, h, k in (("control, 12 spins", "ed", 12, 1.3, .4, dict(n_sites=12, bc_x="open")), (f"{big[0]}, solver {so}", so, 19, J0, .05*J0, big[1])):
        l = J*np.cos(np.pi*np.arange(1, n+1)/(n+1))-h; o = {}; f = lambda: o.setdefault("r", run_experiment(S(family="heisenberg_xyz_chain", Jx=J, Jy=J, Jz=0., hz=h, **k), solver=so)["observables"])
        ok &= _vtjs_cmp(out, f"{nm}: energy", lambda: f()["energy"], float(n*h/2+np.minimum(l, 0).sum()), 1e-6)
        if "r" in o: ok &= _vtjs_cmp(out, "gap", lambda: f()["gap"], float(abs(l).min()), 1e-5)
    return ok, "; ".join(out)

@check("V16-70", "own thermal sum of Kitaev honeycomb blocks with a missing site at 20 K: energy per spin from run_purification_thermodynamics with physical_frame='kitaev_flux' (refusal that names the vacancy ok); controls: the default frame, and the flux frame without a vacancy")
def _():
    import numpy as np
    from equipoise.lab import SpinModelSpec as S
    from equipoise.purification import run_purification_thermodynamics as PU
    out = []; ok = True; v0 = int(_vtjs_rng(42).integers(8)); pos, per = _vtjs_lat("hon", 2, 2, False, True); kT = 1e3*KB*20
    for vac, fr in (((), "kitaev_flux"), ((1,), None), ((1,), "kitaev_flux"), ((v0,), "kitaev_flux")):
        p, b = _vtjs_drop(pos, _vtjs_kit(_vtjs_nn(pos, per, 1.), 0., -1.), vac); e = np.linalg.eigvalsh(_vtjs_H(len(p), b)); w = np.exp(-(e-e[0])/kT)
        ok &= _vtjs_cmp(out, f"vacancies {vac}, frame {fr or 'default'}", lambda: PU(S(family="kitaev_honeycomb", l1=2, l2=2, bc_x="open", bc_y="periodic", K=-1., vacancy_sites=vac), [20.], chi_max=16, compute_susceptibility=False, **(dict(physical_frame=fr) if fr else {})).internal_energy_per_site_meV[0], w@e/w.sum()/len(p), 3e-4, "vacanc" if vac and fr else None)
    return ok, "u " + "; ".join(out)

# ==================== V16-71 to V16-103: finite-temperature dynamics, 1/T1, FTLM/TPQ, CAMPS, vacancies, CCE

def _vdynrng(k):
    import numpy as np
    return np.random.default_rng([int(os.environ.get("AUDIT_SEED", "16")), k])

def _vdynwarn(f):
    """(result or None, text of the refusal, list of the warnings) of a call"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: r, why = f(), ""
        except ValueError as e: r, why = None, "refused"
    return r, why, [str(x.message) for x in w if not issubclass(x.category, (DeprecationWarning, PendingDeprecationWarning))]

def _vdynM(J, D=(0., 0., 0.)):
    """3x3 exchange matrix S_i.M.S_j from J (number or diagonal) and the DM vector D.(S_i x S_j)"""
    import numpy as np
    x, y, z = D; return np.diag(np.ones(3)*J) + np.array([[0, z, -y], [-z, 0, x], [y, -x, 0]], float)

class _vdynED:
    """own full diagonalisation: H = sum S_i.M.S_j - sum h_i.S_i (+ D S_z^2 + bq (S_i.S_j)^2), meV; site 0 is the last factor of the product"""
    def __init__(s, n, bonds, h=(0., 0., 0.), S=.5, D=0., bq=0.):
        import numpy as np
        m = S - np.arange(int(2*S) + 1); P = np.diag(np.sqrt(S*(S+1) - m[1:]*(m[1:] + 1)), 1); o = ((P + P.T)/2, (P - P.T)/2j, np.diag(m)); d = len(m); N = d**n
        s.n = n; s.S = [[np.kron(np.eye(d**(n-1-i)), np.kron(a, np.eye(d**i))).astype(complex) for a in o] for i in range(n)]; H = np.zeros((N, N), complex)
        for i, j, M in bonds:
            M = _vdynM(M) if np.ndim(M) < 2 else np.asarray(M, float); H += sum(M[a, b]*s.S[i][a]@s.S[j][b] for a in range(3) for b in range(3) if M[a, b])
            if bq: X = sum(s.S[i][a]@s.S[j][a] for a in range(3)); H += bq*X@X
        h = np.broadcast_to(np.asarray(h, float), (n, 3))
        for i in range(n): H -= sum(h[i, a]*s.S[i][a] for a in range(3) if h[i, a]); H += D*s.S[i][2]@s.S[i][2]
        s.E, s.U = np.linalg.eigh(H)
    def p(s, T):
        import numpy as np
        w = np.exp(-(s.E - s.E[0])/(1e3*KB*T)); return w/w.sum()
    def gs(s, A): return float((s.U[:, 0].conj()@A@s.U[:, 0]).real)
    def lines(s, A, B, T):
        """weights and energies of <A(t) B> without the static part"""
        import numpy as np
        p = s.p(T); a, b = (s.U.conj().T@X@s.U for X in (A, B)); a = a - np.eye(len(p))*(p@np.diag(a)); b = b - np.eye(len(p))*(p@np.diag(b))
        W = (p[:, None]*a*b.T).ravel(); d = (s.E[None] - s.E[:, None]).ravel(); k = abs(W) > 1e-15; return W[k], d[k]
    def spec(s, A, B, T, w, eta):
        """int dt exp(iwt - (eta t)^2/2) <A(t) B>"""
        import numpy as np
        W, d = s.lines(A, B, T); return np.array([math.sqrt(2*math.pi)/eta*(W*np.exp(-.5*((x - d)/eta)**2)).sum() for x in np.atleast_1d(w)])
    def Sq(s, pos, q, a, r0=None):
        """Fourier sum of the moments 2 S^a with phases exp(-iq(r - r0))"""
        import numpy as np
        x = np.asarray(pos, float); x = x - (0 if r0 is None else x[r0]); return 2*sum(np.exp(-1j*float(x[j]@np.atleast_1d(q)))*s.S[j][a] for j in range(s.n))
    def chi2(s, pos, q, a, T, w, eta):
        """chi''(q, w) = [S(q, w) - S(-q, -w)]/2 of the whole cluster, per site"""
        import numpy as np
        A, B = (s.Sq(pos, k*np.atleast_1d(q), a) for k in (1, -1)); return .5*(s.spec(A, A.conj().T, T, w, eta) - s.spec(B, B.conj().T, T, -np.asarray(w), eta)).real/s.n
    def t1(s, nuc, T, eta, gam=11.298):
        """1/T1 in 1/s of a nucleus that feels the moments 2 S of the sites in nuc = [(site, T per muB)], field along z; ref: Moriya formula, 63Cu 11.298 MHz/T"""
        r = sum(s.spec(A, A, T, 0., eta).real[0] for A in (2*sum(c*s.S[j][a] for j, c in nuc) for a in (0, 1))); return .5*(2e6*math.pi*gam)**2*6.582119569e-13*float(r)

def _vdynring(n, M): return [(i, (i+1) % n, M) for i in range(n)]

def _vdynchain(n, M): return [(i, i+1, M) for i in range(n-1)]

def _vdynhub(n, hop, U, h):
    """own Fock-space diagonalisation of electrons on n orbitals: hop = [(i, j, t)], U on site, -h_i (n_up - n_dn)/2; list of (N, energies)"""
    import numpy as np
    Z, c, e = np.diag([1., -1.]), np.array([[0., 1.], [0., 0.]]), np.eye(2); C = []
    for k in range(2*n):
        A = np.eye(1)
        for m in range(2*n): A = np.kron(A, Z if m < k else c if m == k else e)
        C.append(A)
    occ = [np.diag(A.T@A) for A in C]; H = np.diag(sum(U*occ[i]*occ[n+i] - .5*h[i]*(occ[i] - occ[n+i]) for i in range(n)))
    for i, j, t in hop:
        for s in (0, n): X = C[i+s].T@C[j+s]; H -= t*(X + X.T)
    N = sum(occ).astype(int); return [(m, np.linalg.eigvalsh(H[np.ix_(N == m, N == m)])) for m in range(2*n+1)]

def _vdynhubT(lev, N, T, grand):
    """internal energy of the levels with N electrons (exactly N, or N on average: chemical potential by bisection)"""
    import numpy as np
    E = np.concatenate([e for m, e in lev if grand or m == N]); M = np.concatenate([np.full(len(e), m) for m, e in lev if grand or m == N]); b = 1/(1e3*KB*T); lo, hi = -99., 99.
    for _ in range(100):
        mu = .5*(lo + hi); x = -b*(E - mu*M); p = np.exp(x - x.max()); p /= p.sum(); lo, hi = (mu, hi) if p@M < N else (lo, mu)
    return float(p@E)

def _vdynsub(n, bonds, vac):
    """the spins that remain without the vacancies, renumbered 0, 1, ...: (original numbers, bonds)"""
    act = [i for i in range(n) if i not in vac]; k = {a: i for i, a in enumerate(act)}; return act, [(k[i], k[j], M) for i, j, M in bonds if i in k and j in k]

def _vdynints(x, n):
    """all lists of n different integers inside a nested result (candidates for a map of site numbers)"""
    out = []
    if isinstance(x, dict): out = [q for k, v in x.items() if k != "spec" for q in _vdynints(v, n)]
    elif isinstance(x, (list, tuple)) or hasattr(x, "tolist"):
        x = x.tolist() if hasattr(x, "tolist") else list(x)
        if isinstance(x, list): out = [x] if len(x) == n and all(isinstance(v, int) and not isinstance(v, bool) for v in x) and len(set(x)) == n else [q for v in x for q in _vdynints(v, n)]
    return out

def _vdynhf(sp, T, src, hb, tpq=False):
    """1/T1 of the package with hyperfine_bonds hb = [(displacement, T per muB)]"""
    import equipoise as eq
    if tpq: return float(eq.run_tpq_dynamical_correlations(sp, [T], n_samples=8, seed=3, source_sites=src, hyperfine_bonds=[(list(d), a) for d, a in hb], nmr_isotope="63Cu", omegas_meV=[0., 1.], eta_broadening_meV=.5, t_max_meV_inv=7., dt_meV_inv=.25).nmr_inv_t1_s_inv[0])
    return float(eq.run_finite_t_spin_dynamics(sp, [T], method="exact_lehmann", source_sites=src, hyperfine_bonds=[(list(d), a) for d, a in hb], nmr_isotope="63Cu", omegas_meV=[0., 1.], eta_broadening_meV=.5, t_max_meV_inv=11., dt_meV_inv=.1).nmr_inv_t1_s_inv[0])

def _vdynhc(l1, l2, torus):
    """nearest-neighbour bonds (u, v, gamma) of the honeycomb cluster, site = 2 (a l2 + b) + s, periodic along l2, along l1 only for the torus"""
    c = lambda a, b, s: 2*(a % l1*l2 + b % l2) + s
    return [(c(a, b, 0), c(a + p, b + q, 1), g) for a in range(l1) for b in range(l2) for g, (p, q) in enumerate(((1, 0), (0, 1), (0, 0))) if torus or a + p < l1]

def _vdynjk(J, K, G=0.):
    """the three exchange matrices of the J-K-Gamma model"""
    import numpy as np
    out = []
    for g in range(3): M = J*np.eye(3); M[g, g] += K; M[(g+1) % 3, (g+2) % 3] = M[(g+2) % 3, (g+1) % 3] = G; out.append(M)
    return out

def _vdynlow(n, bonds, h=(0., 0., 0.), k=3, steps=60, tol=1e-9):
    """own block Lanczos (lowest k levels, degenerate ones included) of H = sum S_i.diag(J).S_j - h.sum S_i with bit operations; J has three diagonal entries, h lies in the xz plane"""
    import numpy as np
    N = 1 << n; st = np.arange(N); dg = np.zeros(N); off = {}; bit = [1 - 2.*((st >> i) & 1) for i in range(n)]
    for i, j, J in bonds: s = bit[i]*bit[j]; f = (1 << i) | (1 << j); dg += .25*J[2]*s; off[f] = off.get(f, 0) + .25*(J[0] - J[1]*s)
    for i in range(n): dg -= .5*h[2]*bit[i]; off[1 << i] = -.5*h[0]*np.ones(N)
    F = [(st ^ f, c[:, None]) for f, c in off.items() if abs(c).max() > 0]; ap = lambda X: dg[:, None]*X + sum(c*X[p] for p, c in F)
    b = k + 1; Q = [np.linalg.qr(np.random.default_rng(7).normal(size=(N, b)))[0]]; T = np.zeros((b*steps, b*steps)); old = None
    for m in range(steps):
        X = ap(Q[-1]); B = np.hstack(Q); c = B.T@X; T[:c.shape[0], m*b:(m+1)*b] = c; X = X - B@c; X = X - B@(B.T@X); e = np.linalg.eigvalsh((T[:b*(m+1), :b*(m+1)] + T[:b*(m+1), :b*(m+1)].T)/2 if m == 0 else np.triu(T[:b*(m+1), :b*(m+1)]) + np.triu(T[:b*(m+1), :b*(m+1)], 1).T)[:k]
        if old is not None and abs(e - old).max() < tol*abs(e[0]): break
        old = e; Q.append(np.linalg.qr(X)[0])
    return e

def _vdyncamps(l1, l2, bc, J, K, G=0., **kw):
    import equipoise as eq
    r = eq.run_experiment(eq.SpinModelSpec(family="jkgamma_j3", l1=l1, l2=l2, boundary=bc, J=J, K=K, Gamma=G), solver="camps", **kw); o = r["observables"]; return o, r["certificate"]["eigenstate_quality"].split(" ")[0]

def _vdynlat(a, frac, R, c=(0., 0., 0.)):
    """positions within R of c (without c itself) of a crystal with cell vectors a (rows) and fractional positions frac"""
    import numpy as np
    A = np.asarray(a, float); m = [int(np.ceil((R + 5)*np.linalg.norm(np.linalg.inv(A)[:, k]))) + 1 for k in range(3)]; N = np.stack(np.meshgrid(*[np.arange(-q, q+1) for q in m], indexing="ij"), -1).reshape(-1, 3)
    X = ((N[:, None] + np.asarray(frac, float)[None])@A).reshape(-1, 3) - np.asarray(c, float); r = np.linalg.norm(X, axis=1); return X[(r <= R) & (r > .1)]

_VDYNDIA = [[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0], [.25, .25, .25], [.25, .75, .75], [.75, .25, .75], [.75, .75, .25]]

def _vdyncce(X, gn, B, ax, t, rp, ge=2., ms=(0., -1.), pairs=True, I=.5, cq=0.):
    """own CCE-2 Hahn echo of an electron spin (levels ms) in a bath of spins I at X (Angstrom) with gyromagnetic ratio gn (MHz/T), field vector B (T), unit vector ax, total echo times t (ms), pairs up to rp. Point dipoles, secular in the electron spin; cq: axial quadrupole coupling (MHz) along z"""
    import numpy as np
    m0, h, mb = 4e-7*math.pi, 6.62607015e-34, 9.2740100783e-24; g = gn*1e6; mz = I - np.arange(int(2*I) + 1); D = len(mz); q = np.diag(np.sqrt(I*(I+1) - mz[1:]*(mz[1:] + 1)), 1); o = np.array([(q + q.T)/2, (q - q.T)/2j, np.diag(mz)]); r = np.linalg.norm(X, axis=1); u = X/r[:, None]; A = (m0/(4*math.pi)*ge*mb*g/(r*1e-10)**3)[:, None]*(3*(u@ax)[:, None]*u - ax)
    H = [np.einsum("na,aij->nij", -g*np.asarray(B, float) + m*A, o) + (cq*1e6/(4*I*(2*I - 1))*(3*o[2]@o[2] - I*(I+1)*np.eye(D)) if cq else 0) for m in ms]
    def echo(a, b):
        ea, va = np.linalg.eigh(a); eb, vb = np.linalg.eigh(b); W = np.swapaxes(va.conj(), 1, 2)@vb; Wd = np.swapaxes(W.conj(), 1, 2); out = np.empty((len(a), len(t)), complex)
        for i, x in enumerate(t): tau = x*.5e-3; M = (W*np.exp(-2j*math.pi*eb*tau)[:, None])@Wd; f = np.exp(-2j*math.pi*ea*tau); out[:, i] = np.einsum("mki,mk,mi->m", abs(M)**2, f, f.conj())/a.shape[1]
        return out
    l1 = echo(*H); L = l1.prod(0)
    if not pairs: return L
    d = np.linalg.norm(X[None] - X[:, None], axis=-1); i0, j0 = np.where(np.triu(d <= rp, 1)); cs = 4000 if D == 2 else 400; E = np.eye(D); K = np.array([[np.kron(o[x], o[y]) for y in range(3)] for x in range(3)])
    for c in range(0, len(i0), cs):
        i, j = i0[c:c+cs], j0[c:c+cs]; w = (X[j] - X[i])/d[i, j][:, None]; Hd = np.einsum("mxy,xyij->mij", (m0/(4*math.pi)*h*g*g/(d[i, j]*1e-10)**3)[:, None, None]*(np.eye(3) - 3*w[:, :, None]*w[:, None]), K)
        L = L*(echo(*((np.einsum("mij,kl->mikjl", q[i], E) + np.einsum("ij,mkl->mikjl", E, q[j])).reshape(len(i), D*D, D*D) + Hd for q in H))/(l1[i]*l1[j])).prod(0)
    return L

def _vdyn1e(t, y):
    """last time where |y| crosses 1/e, interpolated in log |y|"""
    import numpy as np
    y = np.log(np.maximum(abs(np.asarray(y)), 1e-12)) + 1; k = np.where(y > 0)[0][-1]; return float("inf") if k == len(t) - 1 else float(t[k] + y[k]/(y[k] - y[k+1])*(t[k+1] - t[k]))

def _vdynvac(host, el, S=1., q=0, B=None, **kw):
    """CCE spec of a vacancy through the documented hand-over: enumerate_defect_candidates, ingest_defect_dft_results, to_cce_spec"""
    import equipoise as eq
    c = eq.enumerate_defect_candidates(host, vacancies=[el])[0]; p = eq.ingest_defect_dft_results(c, charge_state=q, ground_spin=S, g_iso={"value": 2., "source": "literature", "reference": "x"})
    return p.to_cce_spec(**({} if B is None else dict(b_field_T=B)), **kw)

def _vdyny2o3():
    """bixbyite Y2O3 (a = 10.604 A) as CIF text without symmetry, and the fractional positions of Y; ref: Y in 8b and 24d (x = -0.0326), O in 48e (0.391, 0.152, 0.380)"""
    import numpy as np
    at = []
    for el, p in (("Y", (.25, .25, .25)), ("Y", (-.0326, 0., .25)), ("O", (.391, .152, .380))):
        s = set()
        for k in range(3):
            x, y, z = np.roll(p, k)
            for q in ((x, y, z), (.5-x, -y, z+.5), (-x, y+.5, .5-z), (x+.5, .5-y, -z)):
                for g in (1, -1): s |= {tuple(round(round(float(v), 5) % 1, 5) for v in np.array(q)*g + t) for t in (0., .5)}
        at += [(el, v) for v in sorted(s)]
    return "data_Y2O3\n_symmetry_space_group_name_H-M 'P 1'\n" + "".join(f"_cell_length_{c} 10.604\n" for c in "abc") + "".join(f"_cell_angle_{c} 90\n" for c in ("alpha", "beta", "gamma")) + "loop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n" + "".join(f"{e}{i} {e} {v[0]} {v[1]} {v[2]}\n" for i, (e, v) in enumerate(at)), [v for e, v in at if e == "Y"]

def _vdynkit(L, K, loops, steps=16):
    """lowest energy of the Kitaev model on the L x L honeycomb torus with all plaquettes +1 and two given loop signs: own Lanczos from a projected random vector (an upper bound of the exact ground energy)"""
    import numpy as np
    n = 2*L*L; st = np.arange(1 << n); A = lambda a, b: 2*(a % L*L + b % L); z = {}
    for a in range(L):
        for b in range(L):
            for g, (p, q) in enumerate(((1, 0), (0, 1), (0, 0))): u, v = A(a, b), A(a + p, b + q) + 1; s = 1 - 2.*((st >> u ^ st >> v) & 1); z[a, b, g] = (None if g == 2 else st ^ (1 << u | 1 << v), None if g == 0 else -s if g == 1 else s)
    def op(k, x):
        ix, s = z[k[0] % L, k[1] % L, k[2]]; y = x if ix is None else x[ix]; return y if s is None else s*y
    hexa = [[(a, b, 0), (a+1, b-1, 1), (a+1, b-1, 2), (a, b-1, 0), (a, b-1, 1), (a, b, 2)] for a in range(L) for b in range(L)]; wind = [[k for a in range(L) for k in ((a, 0, 0), (a+1, 0, 2))], [k for b in range(L) for k in ((0, b, 1), (0, b+1, 2))]]
    x = np.random.default_rng(1).normal(size=1 << n)
    for lp, sg in [(h, 1) for h in hexa] + list(zip(wind, loops)):
        y = x
        for k in lp: y = op(k, y)
        x = x + sg*y; x = x/np.linalg.norm(x)
    al, be, old = [], [], 0*x
    for _ in range(steps): w = sum(.25*K[k[2]]*op(k, x) for k in z) - (be[-1] if be else 0)*old; al.append(w@x); w = w - al[-1]*x; be.append(np.linalg.norm(w)); old, x = x, w/be[-1]
    return float(np.linalg.eigvalsh(np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1))[0])

@check("V16-71", "T2 of the preset diamond_nv_minus with purified carbon (abundance_overrides 13C = 0.1 %, a random value given as the 12C content, and the natural 1.07 % as control) and of silicon_defect with 0.4 % 29Si, given with the key Si (all three forms are documented): my own CCE-2 of 16 own baths that are large enough (about 500 spins), 25 % "
       "(a warning that the bath radius is too small is ok; the control must be right without one)")
def _():
    import numpy as np, equipoise as eq
    rng = _vdynrng(23); out = []; ok = True; ax = np.ones(3)/3**.5; ez = np.array([0, 0, 1.]); p3 = float(rng.uniform(1.4e-3, 2.4e-3))
    for host, iso, p, a, gn, p0, R0, T0, B, u in (("diamond_nv_minus", "13C", 1e-3, 3.567, 10.7084, .0107, 36., .95, 2., ax), ("diamond_nv_minus", "12C", p3, 3.567, 10.7084, .0107, 36., .95, 2., ax), ("silicon_defect", "Si", 4e-3, 5.431, -8.4655, .0469, 40., 2., 5., ez), ("diamond_nv_minus", "13C", .0107, 3.567, 10.7084, .0107, 36., .95, 2., ax)):
        v = 1 - p if iso == "12C" else p; f = (p0/p)**(1/3); R = R0*f; lat = _vdynlat(np.eye(3)*a, _VDYNDIA, R); g = np.random.default_rng(5); t = T0*p0/p*np.linspace(0, 2, 11); L = np.mean([_vdyncce(lat[g.random(len(lat)) < p], gn, B*u, u, t, 13*f if p < p0 else 12.).real for _ in range(16)], 0); y = _vdyn1e(t, L)
        r, why, wl = _vdynwarn(lambda: eq.compute_cce_hahn_echo_t2(host, b_field_T=B, n_realizations=20, seed=3, abundance_overrides={iso: v})); x = r["T2_ms"]; told = any("radius" in m.lower() and "max_pairs" not in m for m in wl); good = (abs(x/y - 1) < .25 and not (told and p == p0)) or (p < p0 and told); ok &= bool(good)
        out.append(f"{host} {iso} {100*v:.2f} %{' (control)' if p == p0 else ''}: {x:.3g} ms (own {y:.3g})" + (" warned" if told else "") + f" with {r['bath_statistics']['mean_nuclear_spins']:.0f} spins")
    return ok, "T2 " + "; ".join(out)

@check("V16-72", "T2 from echo curves with nuclear modulation. Synthetic curves exp(-(t/T2)^n) M(t), M = 1 at every multiple of the period P: T2 is known, 10 %. O vacancy in Al2O3 through to_cce_spec with default settings, one bath, no quadrupole coupling: 0.75 to 1.25 times the time where my own CCE-2 "
       "for the 27Al spins (5/2), taken at multiples of the revival time 2/(gamma B), falls to 1/e (a warning about modulation, envelope or fit, or T2 = NaN, is ok there and for the curve with 3 points per period)")
def _():
    import numpy as np, equipoise as eq
    from equipoise.cce import fit_cce_stretched_exponential as fit
    from dataclasses import replace
    rng = _vdynrng(26); out = []; ok = True; u = rng.uniform(size=4)
    for T2, n, P, m, N, f in ((.8, 2., .31, 6., 2401, 0), (.8, 1.2, .11, .7, 2401, 1), (.4 + u[0], 1. + 1.5*u[1], .08 + .1*u[2], .4 + .4*u[3], 2001, 1), (.9, 2., .037, 6., 201, 0), (.8, 2., .3, 0., 401, 1)):
        t = np.linspace(0, 2.5*T2, N); s = np.sin(np.pi*t/P)**2; y = np.exp(-(t/T2)**n)*(1 - m*s if f else np.exp(-m*s)); r, why, wl = _vdynwarn(lambda: fit(t, y)); x = float("nan") if r is None else r["T2_ms"]; ok &= bool(abs(x/T2 - 1) < .1 or (N == 201 and (r is None or x != x or wl))); out.append(f"period {P:.3f} ms, {N} points{' (control, no modulation)' if m == 0 else ''}: {x:.3f} (exact {T2:.3f}) ms")
    z = .35216; al = [[x+a, y+b, q+w] for x, y, q in ([0, 0, z], [0, 0, .5-z], [0, 0, 1-z], [0, 0, .5+z]) for a, b, w in ((0, 0, 0), (2/3, 1/3, 1/3), (1/3, 2/3, 2/3))]
    for B in (1., 5.):
        sp = _vdynvac("corundum", "O", B=B); ax = np.array(sp.quantization_axis); ax = ax/np.linalg.norm(ax); X = _vdynlat([[4.759, 0, 0], [-2.3795, 4.759*3**.5/2, 0], [0, 0, 12.991]], al, 11.5, sp.center_cart_A)  # ref: corundum cell, Al at z = 0.35216
        P = 2e-3/(11.0941*B); t = P*np.unique(np.round(np.linspace(6e-3, 24e-3, 13)/P)); y = 1e3*_vdyn1e(t, _vdyncce(X, 11.0941, B*ax, ax, t, 4.5, I=2.5)); r, why, wl = _vdynwarn(lambda: eq.compute_cce_hahn_echo_t2(replace(sp, n_realizations=1, quadrupole_cq_MHz_by_isotope={}))); x = r["T2_us"]
        told = any(k in m.lower() for m in wl for k in ("modul", "envelope of", "fit ", "revival")); good = np.isnan(x) or told or .75*y < x < 1.25*y; ok &= bool(good); out.append(f"V_O in Al2O3 {B:.2f} T: {x:.3g} us (own {y:.1f})" + (" warned" if told else ""))
    return ok, "T2 " + "; ".join(out)

@check("V16-73", "O vacancy (S = 1) in Y2O3 and Al2O3 at the default field 0.05 T of to_cce_spec and in Y2O3 at a random low field, all settings default, no quadrupole coupling: T2 must lie between the times where my own CCE-2 at the revivals 2k/(gamma B) of 89Y or 27Al still gives |L| > 0.7 and where it gives |L| < 0.2, with 30 % added on both sides for other bath radii "
       "(a warning about revivals, modulation or a simulated time window that is too short is ok, NaN too). C vacancy in diamond at 4 T is the control (25 %, no such warning)")
def _():
    import numpy as np, equipoise as eq
    from dataclasses import replace
    rng = _vdynrng(27); out = []; ok = True; cif, Y = _vdyny2o3(); z = .35216; al = [[x+a, y+b, q+w] for x, y, q in ([0, 0, z], [0, 0, .5-z], [0, 0, 1-z], [0, 0, .5+z]) for a, b, w in ((0, 0, 0), (2/3, 1/3, 1/3), (1/3, 2/3, 2/3))]; ac = [[4.759, 0, 0], [-2.3795, 4.759*3**.5/2, 0], [0, 0, 12.991]]
    for nm, host, B, cell, fr, gn, I, R, rp, tk in (("Y2O3", cif, None, np.eye(3)*10.604, Y, -2.0949, .5, 21., 6.5, (1.5, 3., 6., 9., 14., 20.)), ("Y2O3", cif, float(rng.uniform(.06, .1)), np.eye(3)*10.604, Y, -2.0949, .5, 21., 6.5, (1.5, 3., 6., 9., 14., 20.)), ("Al2O3", "corundum", None, ac, al, 11.0941, 2.5, 11.5, 4.5, (.0036, .0072, .0108, .0145, .018, .025))):
        sp = _vdynvac(host, "O", B=B); b = float(np.linalg.norm(sp.b_ext_T)); ax = np.array(sp.quantization_axis); ax = ax/np.linalg.norm(ax); P = 2e-3/abs(gn*b); t = P*np.unique(np.maximum(1, np.round(np.array(tk)/P)))
        L = abs(_vdyncce(_vdynlat(cell, fr, R, sp.center_cart_A), gn, b*ax, ax, t, rp, I=I)); lo = t[L > .7].max(); hi = t[(L < .2) & (t > lo)].min(); lo, hi = .7*lo, 1.3*hi; r, why, wl = _vdynwarn(lambda: eq.compute_cce_hahn_echo_t2(replace(sp, n_realizations=2, quadrupole_cq_MHz_by_isotope={}))); x = r["T2_ms"]
        told = any(k in m.lower() for m in wl for k in ("revival", "modul", "larmor", "simulated time window")); good = np.isnan(x) or told or lo < x < hi; ok &= bool(good); out.append(f"V_O in {nm} {b:.3f} T: {x:.3g} ms (own between {lo:.3g} and {hi:.3g})" + (" warned" if told else ""))
    sp = _vdynvac("diamond", "C", B=4.); ax = np.array(sp.quantization_axis); ax = ax/np.linalg.norm(ax); g = np.random.default_rng(4); lat = _vdynlat(np.eye(3)*3.567, _VDYNDIA, 38., sp.center_cart_A); t = np.linspace(0, 2., 9); y = _vdyn1e(t, np.mean([_vdyncce(lat[g.random(len(lat)) < .0107], 10.7084, 4*ax, ax, t, 13.).real for _ in range(12)], 0))
    r, why, wl = _vdynwarn(lambda: eq.compute_cce_hahn_echo_t2(replace(sp, n_realizations=16))); x = r["T2_ms"]; ok &= bool(abs(x/y - 1) < .25 and not any(k in m.lower() for m in wl for k in ("revival", "modul", "larmor", "simulated time window"))); return ok, "T2 " + "; ".join(out) + f"; V_C in diamond 4 T (control): {x:.3f} ms (own {y:.3f})"

@check("V16-74", "CCE presets with another quantization_axis and the field given as a number: the field lies along this axis (as documented for the dict without preset), so T2 equals the T2 for the field vector along the axis; silicon_defect at 3 T along [111] also within 20 % of my own CCE-2 with 16 own baths (refusal ok)")
def _():
    import numpy as np, equipoise as eq
    rng = _vdynrng(24); out = []; ok = True; v = rng.normal(size=3); v /= np.linalg.norm(v); u = np.ones(3)/3**.5; g = np.random.default_rng(9); lat = _vdynlat(np.eye(3)*5.431, _VDYNDIA, 40.); t = np.linspace(0, 3., 11)
    own = _vdyn1e(t, np.mean([_vdyncce(lat[g.random(len(lat)) < .0469], -8.4655, 3*u, u, t, 13.).real for _ in range(16)], 0))
    for nm, sp, a, B, kw in (("silicon_defect", "silicon_defect", (1, 1, 1), 3., dict(n_realizations=20, seed=7)), ("4h_sic_divacancy", "4h_sic_divacancy", tuple(v), .4, dict(n_realizations=3, seed=2)), ("dict with preset_name diamond_nv_minus", dict(preset_name="diamond_nv_minus"), (1, -1, 1), .3, dict(n_realizations=3, seed=2)), ("dict with the structure diamond (control)", dict(structure_or_cif="diamond"), (1, -1, 1), .3, dict(n_realizations=3, seed=2))):
        w = np.array(a, float)/np.linalg.norm(a); f = lambda b: eq.compute_cce_hahn_echo_t2(dict(sp, quantization_axis=a, b_field_T=b) if isinstance(sp, dict) else sp, **kw, **({} if isinstance(sp, dict) else dict(quantization_axis=a, b_field_T=b)))
        r, why, wl = _vdynwarn(lambda: f(B)); 
        if r is None: ok &= "control" not in nm; out.append(f"{nm}: {why}"); continue
        x, y = r["T2_ms"], f(tuple(float(q) for q in B*w))["T2_ms"]; b = np.array(r["spec"]["b_ext_T"], float); an = math.degrees(math.acos(min(1., abs(b@w)/np.linalg.norm(b)))); good = abs(x/y - 1) < 1e-3 and an < .1 and (nm != "silicon_defect" or abs(x/own - 1) < .2); ok &= bool(good)
        out.append(f"{nm}: T2 {x:.3f} ms, field {an:.1f} degrees off the axis; with the vector {y:.3f} ms" + (f", own {own:.3f} ms" if nm == "silicon_defect" else ""))
    return ok, "; ".join(out)

@check("V16-75", "B vacancy in hexagonal BN through to_cce_spec, bath of 11B only (abundance_overrides), one bath of radius 9.5 A: my own CCE-2 with the 11B quadrupole coupling C_Q = 2.9 MHz along c (ref: literature value for hBN), T2 within 25 % (a warning that names the quadrupole coupling is ok). "
       "Controls: the coupling set by hand; cubic BN, where C_Q = 0 by symmetry (25 %); C vacancy in diamond (spins 1/2 only), no warning about quadrupoles")
def _():
    import numpy as np, equipoise as eq
    from dataclasses import replace
    rng = _vdynrng(30); out = []; ok = True; cell = [[2.504, 0, 0], [-1.252, 2.504*3**.5/2, 0], [0, 0, 6.661]]; bn = {"11B": 1., "10B": 0., "14N": 0., "15N": 0.}
    for B in (5., float(rng.uniform(4, 8))):
        sp, _, w0 = _vdynwarn(lambda: _vdynvac("hbn", "B", q=-1, B=B)); ax = np.array([0, 0, 1.]); X = _vdynlat(cell, [[1/3, 2/3, .25], [2/3, 1/3, .75]], 9.5, sp.center_cart_A); t = np.linspace(0, .09, 19); y, y0 = (1e3*_vdyn1e(t, _vdyncce(X, 13.663, B*ax, ax, t, 4.5, I=1.5, cq=c)) for c in (2.9, 0.))
        r, why, wl = _vdynwarn(lambda: eq.compute_cce_hahn_echo_t2(replace(sp, n_realizations=1, bath_radius_A=9.5, pair_cutoff_A=4.5, abundance_overrides=bn))); x = r["T2_us"]; q = replace(sp, n_realizations=1, bath_radius_A=9.5, pair_cutoff_A=4.5, abundance_overrides=bn, quadrupole_cq_MHz_by_isotope={"11B": 2.9}, quadrupole_axis=(0., 0., 1.)); z = eq.compute_cce_hahn_echo_t2(q)["T2_us"]
        told = any("quadrupol" in m.lower() for m in w0 + wl); ok &= bool((abs(x/y - 1) < .25 or told) and abs(z/y - 1) < .25); out.append(f"{B:.1f} T: {x:.1f} us" + (" warned" if told else "") + f", with the coupling set by hand (control) {z:.1f} us (own {y:.1f}, without the coupling {y0:.1f}); {len(X)} spins")
    fcc = [[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]]; cif = "data_BN\n_symmetry_space_group_name_H-M 'P 1'\n" + "".join(f"_cell_length_{c} 3.615\n" for c in "abc") + "".join(f"_cell_angle_{c} 90\n" for c in ("alpha", "beta", "gamma")) + "loop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n" + "".join(f"{e}{i} {e} {v[0]+q} {v[1]+q} {v[2]+q}\n" for e, q in (("B", 0), ("N", .25)) for i, v in enumerate(fcc))
    sp, _, w0 = _vdynwarn(lambda: _vdynvac(cif, "B", q=-1, B=5.)); ax = np.array(sp.quantization_axis); ax = ax/np.linalg.norm(ax); X = _vdynlat(np.eye(3)*3.615, fcc, 8., sp.center_cart_A); t = np.linspace(0, .09, 19); y = 1e3*_vdyn1e(t, _vdyncce(X, 13.663, 5*ax, ax, t, 4., I=1.5)); x = eq.compute_cce_hahn_echo_t2(replace(sp, n_realizations=1, bath_radius_A=8., pair_cutoff_A=4., abundance_overrides=bn))["T2_us"]
    r, why, wl = _vdynwarn(lambda: eq.compute_cce_hahn_echo_t2(replace(_vdynvac("diamond", "C", B=4.), n_realizations=1))); told = any("quadrupol" in m.lower() for m in wl); ok &= bool(abs(x/y - 1) < .25 and not told); return ok, "T2 " + "; ".join(out) + f"; cubic BN {x:.1f} us (own {y:.1f}); diamond{'' if told else ' not'} warned"

@check("V16-76", "CCE dict with preset_name and structure_or_cif together: if the result carries the name of the preset, it must be the preset (axis along c for hbn_vb_minus and 4h_sic_divacancy, T2 of the preset call); otherwise another label, a refusal or a warning. The dict with preset_name alone is the control")
def _():
    import numpy as np, equipoise as eq
    out = []; ok = True
    for nm, st, B in (("hbn_vb_minus", "hbn", 5.), ("4h_sic_divacancy", "4h_sic", 2.), ("diamond_nv_minus", "diamond", 2.), ("4h_sic_divacancy", None, 2.)):
        kw = dict(b_field_T=B, n_realizations=2, seed=3, **({"bath_radius_A": 9.} if st == "hbn" else {})); p = eq.compute_cce_hahn_echo_t2(nm, **kw)["T2_ms"]; r, why, wl = _vdynwarn(lambda: eq.compute_cce_hahn_echo_t2({"preset_name": nm, **({"structure_or_cif": st} if st else {}), **kw})); told = any("preset" in m.lower() for m in wl)
        if r is None: ok &= st is not None; out.append(f"{nm}: {why}"); continue
        x = r["T2_ms"]; a = np.array(r["spec"]["quantization_axis"], float); same = abs(x/p - 1) < 1e-3; ok &= bool(same or (st and (told or r["preset_name"] != nm))); out.append(f"{nm} + {st or 'nothing (control)'}: label {r['preset_name']}, axis [{a[0]:.2f} {a[1]:.2f} {a[2]:.2f}], T2 {x:.4g} ms (preset {p:.4g})")
    return ok, "; ".join(out)

@check("V16-77", "diamond_nv_minus at 2 to 7 mT with a short time window that ends before the first 13C revival 2/(gamma B): the single-spin collapse is not T2. My own CCE-2 at the revivals gives |L| > 0.6 at a time far beyond the window, so the reported T2 must be longer than that time, NaN or inf, or a warning about revivals or modulation must come (a hint to take an even shorter grid is wrong). The same window at 5 T is the control (no refusal, no warning about modulation)")
def _():
    import numpy as np, equipoise as eq
    rng = _vdynrng(28); out = []; ok = True; u = np.ones(3)/3**.5; lat = _vdynlat(np.eye(3)*3.567, _VDYNDIA, 32.); g = np.random.default_rng(2)
    for B, tm, n in ((.003, .05, 81), (.007, .025, 61), (float(rng.uniform(.002, .004)), .05, 61), (5., .05, 81)):
        P = 2e-3/(10.7084*B); t = np.array([P*max(1, round(.35/P))]); L = float(np.mean([_vdyncce(lat[g.random(len(lat)) < .0107], 10.7084, B*u, u, t, 11.).real for _ in range(6)])); r, why, wl = _vdynwarn(lambda: eq.compute_cce_hahn_echo_t2("diamond_nv_minus", b_field_T=B, n_realizations=8, seed=5, times_ms=np.linspace(0, tm, n))); free = B < 1; told = any(k in m.lower() for m in wl for k in ("revival", "modul", "larmor", "collapse"))
        x = float("nan") if r is None else r["T2_ms"]; good = L > .6 and ((free and (r is None or told)) or (r is not None and not told and not x < t[0])); ok &= bool(good); out.append(f"{1e3*B:.3g} mT, window {tm} ms{'' if free else ' (control)'}: {why or f'{x:.3g} ms'}, {'warned' if told else 'no warning about the modulation'} (own |L| = {L:.2f} at {t[0]:.2f} ms)")
    return ok, "T2 " + "; ".join(out)

@check("V16-78", "T2 of a Si vacancy in natural silicon through to_cce_spec with default lengths, 32 baths: my own CCE-2 with 16 own baths of radius 48 A and pairs up to 15 A, 8 % (standard errors about 1.5 %) (a warning about the bath radius or the pair cutoff is ok). C vacancy in diamond is the control, 12 %, no such warning")
def _():
    import numpy as np, equipoise as eq
    from dataclasses import replace
    rng = _vdynrng(29); out = []; ok = True
    for host, el, B, a, p, gn, R, rp, tk, tol in (("silicon", "Si", float(rng.uniform(2, 8)), 5.431, .0468, -8.4655, 48., 15., (1.4, 1.7, 2., 2.4), .08), ("diamond", "C", 4., 3.567, .0107, 10.7084, 42., 14., (.7, .9, 1.1, 1.4), .12)):
        sp = _vdynvac(host, el, B=B); ax = np.array(sp.quantization_axis); ax = ax/np.linalg.norm(ax); lat = _vdynlat(np.eye(3)*a, _VDYNDIA, R, sp.center_cart_A); g = np.random.default_rng(6); t = np.array(tk); y = _vdyn1e(t, np.mean([_vdyncce(lat[g.random(len(lat)) < p], gn, B*ax, ax, t, rp).real for _ in range(16)], 0))
        r, why, wl = _vdynwarn(lambda: eq.compute_cce_hahn_echo_t2(replace(sp, n_realizations=32, seed=4))); x = r["T2_ms"]; told = any(k in m.lower() and "max_pairs" not in m for m in wl for k in ("radius", "cutoff")); ok &= bool((abs(x/y - 1) < tol and not (told and el == "C")) or (el == "Si" and told)); out.append(f"{host} {B:.1f} T{' (control)' if el == 'C' else ''}: {x:.3f} +- {r['T2_se_ms']:.3f} ms (own {y:.3f}), R {sp.bath_radius_A:.0f} A, pairs to {sp.pair_cutoff_A:.0f} A")
    return ok, "T2 " + "; ".join(out)

@check("V16-79", "standard error of T2 from a single bath (n_realizations=1): one sample says nothing about the scatter, so T2_se_ms must be NaN, inf or None (refusal or warning ok); 0 is wrong, other seeds give other values. Several baths are the control: standard error 0.2 to 5 times the scatter of the single baths divided by sqrt(n)")
def _():
    import numpy as np, equipoise as eq
    out = []; ok = True; sd = int(_vdynrng(25).integers(1, 1000))
    for nm, host, kw in (("NV, 2 T", "diamond_nv_minus", dict(b_field_T=2.)), ("4H-SiC divacancy, 1 T", "4h_sic_divacancy", dict(b_field_T=1.))):
        one = [_vdynwarn(lambda: eq.compute_cce_hahn_echo_t2(host, n_realizations=1, seed=sd + k, **kw)) for k in range(5)]; x = np.array([r["T2_ms"] for r, _, _ in one if r]); se = [r["T2_se_ms"] for r, _, _ in one if r]; told = all(any(("error" in m.lower() or "realization" in m.lower()) for m in wl) for _, _, wl in one)
        good = told or all(s is None or not np.isfinite(s) for s in se); m = eq.compute_cce_hahn_echo_t2(host, n_realizations=12, seed=sd, **kw); c = m["T2_se_ms"]/(np.std(x, ddof=1)/12**.5) if len(x) > 1 else 1.; ok &= bool(good and .2 < c < 5)
        out.append(f"{nm}: one bath {', '.join(f'{a:.3f} +- {b}' for a, b in zip(x[:3], se))} ms, scatter of 5 baths {np.std(x, ddof=1) if len(x) > 1 else float('nan'):.3f} ms; 12 baths (control) {m['T2_ms']:.3f} +- {m['T2_se_ms']:.3f} ms")
    return ok, "; ".join(out)

@check("V16-80", "S^zz(q, w) and chi''zz(q, w) of open clusters without mirror symmetry (random exchange), default source sites, exact, TPQ and MPS route, from my own diagonalisation: either the spectra of the whole cluster, sum_ij exp(-iq(r_i - r_j)) S_ij(w)/N, "
       "or the real part of the spectra averaged over the source sites that the result reports (S cut at 0 only with a warning); no weight above the highest excitation energy. One explicit source site: the latter (refusal or warning ok)")
def _():
    import numpy as np, equipoise as eq
    rng = _vdynrng(11); S = eq.SpinModelSpec; out = []; ok = True; w = np.linspace(0, 12, 17); J1 = (1.5, .6, .9, 1.4, .5, 1.1); J2 = rng.uniform(.5, 1.6, 6); T2 = float(rng.uniform(3, 8)); f = S(family="triangular_2d", l1=3, l2=2, boundary="open", J=1.3); m = f.to_frustrated_2d_model()
    chain = lambda J: (S(family="custom_spin_lattice", n_sites=len(J) + 1, custom_bonds=[(i, i+1, float(x)) for i, x in enumerate(J)]), len(J) + 1, [(i, i+1, x) for i, x in enumerate(J)], np.arange(len(J) + 1.)[:, None]); tri = (f, 6, [(b.u, b.v, _vdynM((b.j_xy, b.j_xy, b.j_z), b.dm_vec)) for b in m.bonds], np.asarray(m.site_positions, float))
    for nm, (sp, n, B, pos), T, eta, kw in (("chain of 7", chain(J1), 4., .5, {}), (f"random chain of 7, {T2:.1f} K, TPQ", chain(J2), T2, 1.5, dict(n_samples=100, seed=1)), ("the same, MPS", chain(J2), T2, 1.5, dict(method="barthel_tfd", chi_dyn=16, chi_cool=16)),
                                            ("random chain of 6, source site 1", chain(J2[:5]), T2, .5, dict(source_sites=[1])), ("open triangular 3x2 (control)", tri, 4., .5, {})):
        e = _vdynED(n, B); run = eq.run_tpq_dynamical_correlations if "TPQ" in nm else eq.run_finite_t_spin_dynamics; free = "source_sites" in kw; tol = .02 if eta < 1 else .12 if "TPQ" in nm else .06
        r, why, wl = _vdynwarn(lambda: run(sp, [T], omegas_meV=w, eta_broadening_meV=eta, t_max_meV_inv=6/eta, dt_meV_inv=.1 if eta < 1 else .2, **kw))
        if r is None: ok &= free; out.append(f"{nm}: {why}"); continue
        x, y = np.asarray(r.sqw_components)[0, 2], np.asarray(r.chi_imag_components)[0, 2]; Q = np.asarray(r.q_vectors); src = [int(k) for k in r.source_sites]
        whole = lambda q, v: (lambda P: e.spec(P, P.conj().T, T, v, eta).real/n)(e.Sq(pos, q, 2)); part = lambda q, v: sum(e.spec(e.Sq(pos, q, 2, k), 2*e.S[k][2], T, v, eta).real for k in src)/len(src)
        (A, XA), (C, XC) = ((np.array([g(q, w) for q in Q]), np.array([.5*(g(q, w) - g(-q, -w)) for q in Q])) for g in (whole, part)); d = lambda u, v, z: float(max(abs(x - u).max()/A.max(), abs(y - v).max()/abs(z).max())); a, c = d(A, XA, XA), d(C, XC, XA); cut = float(abs(x - np.maximum(C, 0)).max()/A.max())
        top = w > e.E[-1] - e.E[0] + 5*eta; tail = float(abs(x[:, top]).max()/A.max()) if top.any() else 0.; good = ((a < tol and not free) or c < tol or (cut < tol and bool(wl))) and tail < .002 or (free and bool(wl)); ok &= good
        out.append(f"{nm}: " + ("right" if good and not wl else f"differs from the whole cluster by {100*a:.0f} % of the maximum, from the average over the sources {tuple(src)} by {100*c:.0f} %, weight above the top level {100*tail:.1f} %, {len(wl)} warnings"))
    return ok, "; ".join(out)

@check("V16-81", "1/T1 of a nucleus that feels its own site and its neighbours (hyperfine_bonds) on clusters without translation symmetry (custom graphs with positions, ring with a vacancy): correlation function of the hyperfine field at the nucleus "
       "from my own diagonalisation, Moriya formula, 63Cu (30 % allowed for the sampling noise of TPQ) (refusal or a warning about the rate ok, except for the ring without a vacancy)")
def _():
    import numpy as np, equipoise as eq
    rng = _vdynrng(12); S = eq.SpinModelSpec; out = []; ok = True; J = rng.uniform(.8, 1.6, 6); T2 = float(rng.uniform(5, 10)); graph = lambda n, B, P: eq.CrystalSpinGraph(n, B, site_positions=P, g_tensor=2*np.eye(3)).to_spec()
    n7, P7 = [((1., 0, 0), .3), ((-1., 0, 0), .3)], np.array([[float(i), 0, 0] for i in range(7)]); B1, B2 = _vdynchain(7, 1.2), [(i, i+1, float(x)) for i, x in enumerate(J)]
    P6 = np.array([[2.5*i, 2.5*j, 0] for i in range(2) for j in range(3)]); B6 = [(3*i+j, 3*i+j+1, 1.2) for i in (0, 1) for j in (0, 1)] + [(j, 3+j, .7) for j in range(3)]; act, br = _vdynsub(8, _vdynring(8, 1.2), (4,)); on = [((0., 0, 0), 1.)]
    for nm, sp, e, T, src, hb, nuc, free in (("open chain of 7, own site", graph(7, B1, P7), _vdynED(7, B1), 8., 2, on, [(2, 1.)], True), ("same, with neighbours", graph(7, B1, P7), _vdynED(7, B1), 8., 2, on + n7, [(2, 1.), (1, .3), (3, .3)], True),
                                             (f"random chain of 7, {T2:.1f} K, neighbours only", graph(7, B2, P7), _vdynED(7, B2), T2, 3, n7, [(2, .3), (4, .3)], True), ("2x3 graph, spacing 2.5, 3 neighbours", graph(6, B6, P6), _vdynED(6, B6), 8., 1, [((2.5, 0, 0), .4), ((0, 2.5, 0), .4), ((0, -2.5, 0), .4)], [(4, .4), (0, .4), (2, .4)], True), ("2x3 graph, spacing 2.5, 3 neighbours, TPQ", graph(6, B6, P6), _vdynED(6, B6), 8., 1, [((2.5, 0, 0), .4), ((0, 2.5, 0), .4), ((0, -2.5, 0), .4)], [(4, .4), (0, .4), (2, .4)], True),
                                             ("ring of 8, spin 4 removed, with neighbours", S(family="heisenberg_xyz_chain", n_sites=8, boundary="ring", J=1.2, vacancy_sites=(4,)), _vdynED(7, br), 8., 2, [((0.,), 1.), ((1.,), .3), ((-1.,), .3)], [(2, 1.), (1, .3), (3, .3)], True),
                                             ("ring of 6, with neighbours (control)", S(family="heisenberg_xyz_chain", n_sites=6, boundary="ring", J=1.2), _vdynED(6, _vdynring(6, 1.2)), 8., 2, [((0.,), 1.), ((1.,), .3), ((-1.,), .3)], [(2, 1.), (1, .3), (3, .3)], False)):
        x, why, wl = _vdynwarn(lambda: _vdynhf(sp, T, (src,), hb, "TPQ" in nm)); y = e.t1(nuc, T, .5); told = any(k in m.lower() for m in wl for k in ("hyperfine", "t1", "t_1", "relaxation")); good = (free and (x is None or told)) or (x is not None and not (told and not free) and abs(x/y - 1) < (.3 if "TPQ" in nm else .02)); ok &= good
        out.append(f"{nm}: " + (why or f"{x:.0f} (exact {y:.0f}" + (", warning)" if told else ")")))
    return ok, "1/T1 in 1/s: " + "; ".join(out)

@check("V16-82", "1/T1 of a nucleus that feels two neighbouring spins equally (hyperfine_bonds: 0 and the bond vector d) on periodic lattices with several sites per cell, honeycomb 2x2 torus and kagome: correlation function of S(r) + S(r + d) "
       "from my own diagonalisation, Moriya formula, 63Cu; a refusal is ok, except for the ring (a Bravais lattice)")
def _():
    import numpy as np, equipoise as eq
    from equipoise.jkgamma import JKGammaJ3Honeycomb
    rng = _vdynrng(13); S = eq.SpinModelSpec; out = []; ok = True; J2, T2 = float(rng.uniform(1.2, 1.8)), float(rng.uniform(2, 5)); c = lambda i, j, s: 2*(i % 2*2 + j % 2) + s
    hc = [(c(i, j, 0), c(i + p, j + q, 1), J2) for i in (0, 1) for j in (0, 1) for p, q in ((1, 0), (0, 1), (0, 0))]; kg = S(family="kagome_2d", l1=2, l2=1, boundary="cylinder", J=1.5); f = kg.to_frustrated_2d_model(); P = np.asarray(f.site_positions, float); ke = _vdynED(6, [(b.u, b.v, _vdynM((b.j_xy, b.j_xy, b.j_z), b.dm_vec)) for b in f.bonds])
    h = JKGammaJ3Honeycomb(l1=4, l2=4, K=1., bc_x="open", bc_y="open"); dz = np.asarray(h.positions)[h.site_index(1, 1, 1)] - np.asarray(h.positions)[h.site_index(1, 1, 0)]  # the coordinates are input only
    for nm, sp, e, T, d, s, free in (("kagome, spins 0 and 2, 6 K", kg, ke, 6., P[2] - P[0], (0, 2), True), ("kagome, spins 0 and 1, 2 K", kg, ke, 2., P[1] - P[0], (0, 1), True),
                                     (f"honeycomb z bond, J = {J2:.2f}, {T2:.1f} K", S(family="jkgamma_j3", l1=2, l2=2, boundary="torus", J=J2, K=0.), _vdynED(8, hc), T2, dz, (0, 1), True), ("ring of 6 (control)", S(family="heisenberg_xyz_chain", n_sites=6, boundary="ring", J=1.5), _vdynED(6, _vdynring(6, 1.5)), 6., np.array([1.]), (2, 3), False)):
        y = e.t1([(k, 1.) for k in s], T, .5); x, why, wl = _vdynwarn(lambda: _vdynhf(sp, T, (s[0],), [(0*d, 1.), (d, 1.)])); good = (free and x is None) or (x is not None and abs(x/y - 1) < .02); ok &= good; out.append(f"{nm}: " + (why or f"{x:.1f} (exact {y:.1f})"))
    return ok, "1/T1 in 1/s: " + "; ".join(out)

@check("V16-83", "uniform static susceptibility chi_kubo_sum_rule_emu_per_mol (and its tensor) of Heisenberg rings with weak exchange, default time grid and broadening: Kubo sum over my own exact levels, N_A muB^2 = 0.032328 emu/mol meV, "
       "2 % for the exact route, 25 % for TPQ (a warning that names the susceptibility or the broadening is ok; the control must be right without one)")
def _():
    import numpy as np, equipoise as eq
    rng = _vdynrng(14); out = []; ok = True; j3, z3 = float(rng.uniform(.15, .4)), float(rng.uniform(1.1, 1.6))
    for nm, n, J, T, tpq, free in (("ring of 6, J = 0.1 meV", 6, (.1, .1, .1), (1., 2.), 0, True), (f"XXZ ring of 5, J = {j3:.2f}, {z3*j3:.2f} meV", 5, (j3, j3, z3*j3), (1., 3.), 0, True), ("ring of 6, J = 0.1 meV, TPQ", 6, (.1, .1, .1), (1., 2.), 1, True), ("ring of 6, J = 4 meV (control)", 6, (4., 4., 4.), (20., 50.), 0, False)):
        e = _vdynED(n, _vdynring(n, np.array(J))); ref = []
        for t in T:
            r = []
            for a in (0, 2):
                M = 2*sum(e.S[i][a] for i in range(n)); W, d = e.lines(M, M, t); b = 1/(1e3*KB*t); r.append(.0323281*float((W*np.where(abs(d)*b < 1e-9, b, -np.expm1(-b*d)/np.where(d == 0, 1, d))).real.sum())/n)
            ref.append(r)
        sp = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=n, boundary="ring", Jx=J[0], Jy=J[1], Jz=J[2]); r, why, wl = _vdynwarn(lambda: eq.run_tpq_dynamical_correlations(sp, T, n_samples=40, seed=5) if tpq else eq.run_finite_t_spin_dynamics(sp, T, method="exact_lehmann"))
        if r is None: ok &= free; out.append(f"{nm}: {why}"); continue
        x = np.asarray(r.chi_kubo_sum_rule_emu_per_mol)[:, [0, -1]]/np.array(ref); y = np.asarray(r.chi_kubo_sum_rule_tensor_emu_per_mol); y = np.stack([y[:, 0, 0], y[:, 2, 2]], 1)/np.array(ref)
        told = any(k in m.lower() for m in wl for k in ("suscept", "chi_kubo", "broaden", "eta_")); good = (bool((abs(x - 1) < (.25 if tpq else .02)).all() and (abs(y - 1) < (.25 if tpq else .02)).all()) and (free or not told)) or (free and told); ok &= good
        out.append(f"{nm}: " + ", ".join(f"{v[1]:.4g} times the exact value at {t:g} K" for t, v in zip(T, x)) + (" (warning)" if told else ""))
    return ok, "chi_zz " + "; ".join(out)

@check("V16-84", "chi''(q, w) = [S(q, w) - S(-q, -w)]/2 of spin rings and of a triangular torus with DM exchange in a field, TPQ route, from my own diagonalisation, 20 % allowed for the sampling noise "
       "(measured up to 13 %); for a list of q without -q a refusal or a warning is ok, for the default mesh it is not")
def _():
    import numpy as np, equipoise as eq
    rng = _vdynrng(1); out = []; ok = True; w = np.array([0., 1., 2., 3., 4.5, 6.]); u = rng.uniform(size=3)
    def one(nm, sp, s, pos, ql, free, ns=12):
        nonlocal ok
        r, why, wl = _vdynwarn(lambda: eq.run_tpq_dynamical_correlations(sp, [5.], q_vectors=ql, source_sites=[0], n_samples=ns, seed=7, t_max_meV_inv=3.5, dt_meV_inv=.25, omegas_meV=w, eta_broadening_meV=1.))
        if r is None: ok &= free; out.append(f"{nm}: {why}"); return
        y = np.array([[s.chi2(pos, q, a, 5., w, 1.) for q in np.asarray(r.q_vectors)] for a in range(3)]); d = float(abs(np.asarray(r.chi_imag_components)[0] - y).max()/abs(y).max())
        told = any(k in m.lower() for m in wl for k in ("-q", "chi", "q_vectors", "momentum", "inversion")); ok &= d < .2 or (free and told); out.append(f"{nm}: {100*d:.0f} %" + (" (warning)" if told else ""))
    for nm, n, J, Dz, h, ql in (("4-ring, q = pi/2", 4, .4, 1.5, 3., [1]), ("random 5-ring, q = 2pi/5", 5, .2 + .4*u[0], 1.3 + .4*u[1], 2.7 + .6*u[2], [1]), ("4-ring, q = +-pi/2 (control)", 4, .4, 1.5, 3., [1, -1])):
        one(nm, eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=n, boundary="ring", J=J, Dm=(0., 0., Dz), B_cubic=(0., 0., h)), _vdynED(n, _vdynring(n, _vdynM(J, (0, 0, Dz))), (0, 0, h)), np.arange(n)[:, None], [[2*math.pi*k/n] for k in ql], len(ql) == 1)
    sp = eq.SpinModelSpec(family="triangular_2d", l1=2, l2=3, boundary="torus", J=.3, Dm=(0., 0., .8), B_cubic=(0., 0., 3.5)); m = sp.to_frustrated_2d_model()
    one("2x3 triangular torus, default mesh", sp, _vdynED(6, [(b.u, b.v, _vdynM((b.j_xy, b.j_xy, b.j_z), b.dm_vec)) for b in m.bonds], (0, 0, 3.5)), np.asarray(m.site_positions, float), None, False)
    return ok, "largest error of chi''(q, w) relative to its maximum: " + "; ".join(out)

@check("V16-85", "chi''(q, w) of a ring of Ce3+ doublets |m = +-1/2> (g_J = 6/7, so J = (3 sx, 3 sy, sz)) with DM exchange in a field along z, LocalMultipletExpansion, from my own diagonalisation; "
       "by definition it cannot depend on which other q are in the list, and 2pi - q is the same point as -q (for a list without -q a refusal or a warning is ok)")
def _():
    import numpy as np, equipoise as eq
    rng = _vdynrng(2); out = []; ok = True; w = np.linspace(-5, 5, 41); A = np.diag([3., 3., 1.]); u = rng.uniform(size=3)
    ion = eq.solve_single_ion({"shell": "Ce3+", "crystal_field": {"stevens": {"B20": .7}}})
    for n, T, Dz, B, k in ((4, 6., .1, 20., 1), (5, 5. + 5*u[0], .06 + .06*u[1], 15. + 10*u[2], 2)):
        M = _vdynM((.12, .12, .3), (0, 0, Dz)); L = eq.LocalMultipletExpansion.from_angular_momentum_exchange(ion, keep=2, num_sites=n, bonds=[(i, (i+1) % n, "a") for i in range(n)], bond_j_tensors_meV={"a": M}, generator="J",
            site_positions=np.array([[i, 0, 0] for i in range(n)], float), applied_field_cubic_T=(0, 0, B)); g = 6/7*np.array([3., 3., 1.]); s = _vdynED(n, _vdynring(n, A@M@A), (0, 0, -g[2]*.057883818*B)); pos = np.array([[i, 0., 0.] for i in range(n)]); q = 2*math.pi*k/n
        y = np.array([(g[a]/2)**2*s.chi2(pos, (q, 0, 0), a, T, w, .5) for a in range(3)])
        for nm, ql, free in (("q and -q (control)", [q, -q], False), ("q alone", [q], True), ("q and 2pi - q", [q, 2*math.pi - q], False)):
            r, why, wl = _vdynwarn(lambda: L.solve([T], method="exact_lehmann", compute_dynamics=True, omegas_meV=w, eta_broadening_meV=.5, q_vectors=[[x, 0., 0.] for x in ql]))
            if r is None: ok &= free; out.append(f"{nm}: {why}"); continue
            d = float(abs(np.asarray(r.chi_imag_components)[0][:, 0] - y).max()/abs(y).max()); told = any(k in m.lower() for m in wl for k in ("-q", "chi", "q_vectors", "momentum", "inversion")); ok &= d < .01 or (free and told); out.append(f"{nm}: {100*d:.1f} %" + (" (warning)" if told else ""))
    return ok, "largest error of chi''(q, w), rings of 4 and 5: " + "; ".join(out)

@check("V16-86", "relaxation index of an NV centre above a spin ring with lattice_vectors_angstrom in its metadata: the magnetic dipole field has no length of its own, so index(40 A)/index(20 A) for the lattice constant a equals index(80 A)/index(40 A) for 2 a; "
       "and the index must depend on a (refusal ok). Control, no refusal: an open chain whose site_positions are in A, so that q is in 1/A already; for q = +-0.1/A the ratio is exp(-2 q 20 A)")
def _():
    import numpy as np, equipoise as eq
    rng = _vdynrng(15); out = []; ok = True; a3, s3 = float(rng.uniform(3., 6.)), float(rng.uniform(1.5, 3.))
    for n, a, s, kw in ((6, 3.9, 2., {}), (5, a3, s3, {}), (6, a3, s3, dict(method="barthel_tfd", chi_dyn=8, chi_cool=8, t_max_meV_inv=1.5))):
        f = lambda a, d: float(eq.run_finite_t_spin_dynamics(eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=n, boundary="ring", J=3., metadata={"lattice_vectors_angstrom": [[a, 0, 0], [0, 10., 0], [0, 0, 10.]]}), [25.], nv_standoff_angstrom=d, **kw).nv_relaxation_rate_index[0])
        r, why, wl = _vdynwarn(lambda: [f(a, 20.), f(a, 40.), f(s*a, 20.*s), f(s*a, 40.*s), f(s*a, 20.)])
        if r is None: out.append(f"ring of {n}: {why}"); continue
        u, v = r[1]/r[0], r[3]/r[2]; good = r[0] > 0 and abs(math.log(u/v)) < .05 and abs(r[4]/r[0] - 1) > .01; ok &= good
        out.append(f"ring of {n}{', MPS route' if kw else ''}, a = {a:.2f} A: ratio {u:.1e}, {s*a:.2f} A with distances times {s:.2f}: {v:.1e} (must agree); at 20 A index {r[0]:.3e} for {a:.2f} A, {r[4]:.3e} for {s*a:.2f} A")
    P = [[3.9*i, 0, 0] for i in range(6)]; sp = eq.SpinModelSpec(family="custom_spin_lattice", n_sites=6, custom_bonds=[(i, i+1, 3.) for i in range(5)], site_positions=P, metadata={"lattice_vectors_angstrom": [[3.9, 0, 0], [0, 10., 0], [0, 0, 10.]], "positions_angstrom": P})
    r, why, wl = _vdynwarn(lambda: [float(eq.run_finite_t_spin_dynamics(sp, [25.], q_vectors=[[.1, 0, 0], [-.1, 0, 0]], nv_standoff_angstrom=d).nv_relaxation_rate_index[0]) for d in (20., 40.)]); x = r[1]/r[0] if r else float("nan"); ok &= abs(x/math.exp(-4.) - 1) < .01
    return ok, "; ".join(out) + f"; chain with positions in A (control): ratio {why or f'{x:.5f}'} (exact {math.exp(-4.):.5f})"

@check("V16-87", "run_tpq_dynamical_correlations with a source site that does not exist (-1, -3, n, 40, 5000; ring of 4 and 3x2 triangular cylinder), run in a process of its own: it must be refused with ValueError or IndexError, "
       "neither a number nor a crash; site n-1 is the control (30 % of the rate from my own diagonalisation)")
def _():
    import equipoise as eq
    f = eq.SpinModelSpec(family="triangular_2d", l1=3, l2=2, boundary="cylinder", J=1.).to_frustrated_2d_model(); own = dict(ring=_vdynED(4, _vdynring(4, 1.)).t1([(3, 1.)], 5., 1.), triangle=_vdynED(6, [(b.u, b.v, _vdynM((b.j_xy, b.j_xy, b.j_z), b.dm_vec)) for b in f.bonds]).t1([(5, 1.)], 5., 1.))
    code = """import sys, equipoise as eq
for fam, n in (("ring", 4), ("triangle", 6)):
    sp = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, boundary="ring", J=1.) if fam == "ring" else eq.SpinModelSpec(family="triangular_2d", l1=3, l2=2, boundary="cylinder", J=1.)
    for s in (n-1, -1, -3, n) + ((40,) if fam == "ring" else (5000,)):
        print("@", fam, s, end=" ", flush=True)
        try: print("%.1f" % eq.run_tpq_dynamical_correlations(sp, [5.], source_sites=[s], nmr_isotope="63Cu", n_samples=12, omegas_meV=[0., 1.], eta_broadening_meV=1., t_max_meV_inv=4., dt_meV_inv=.2).nmr_inv_t1_s_inv[0], flush=True)
        except (ValueError, IndexError): print("refused", flush=True)
        except Exception as e: print(type(e).__name__, flush=True)
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=100); L = [x.split() + [f"crash (exit code {p.returncode})"] for x in p.stdout.split("@")[1:]]; ok = p.returncode == 0 and len(L) == 10
    for fam, s, r, *_ in L: ok &= (r[0].isdigit() and abs(float(r)/own[fam] - 1) < .3) if int(s) == (3 if fam == "ring" else 5) else r == "refused"
    return ok, "1/T1 in 1/s: " + ", ".join(f"{f} site {s}: {r}" + (f" (exact {own[f]:.1f})" if int(s) == (3 if f == "ring" else 5) else "") for f, s, r, *_ in L) + ("" if L else f"no output, exit code {p.returncode}")

@check("V16-88", "1/T1 with an explicit source_sites on a chain with a vacancy (vacancy_sites uses the original numbers): the rate of the site that was asked for, from my own diagonalisation, 63Cu, 1 T/muB; "
       "the empty site must be refused (a warning that names the vacancy or the numbering is ok)")
def _():
    import numpy as np, equipoise as eq
    rng = _vdynrng(8); out = []; ok = True; v = int(rng.integers(1, 4)); T = float(rng.uniform(4, 8)); kw = dict(nmr_isotope="63Cu", omegas_meV=[0., 1.], eta_broadening_meV=.5, dt_meV_inv=.1)
    F = dict(Lehmann=(lambda sp, T, s: eq.run_finite_t_spin_dynamics(sp, [T], method="exact_lehmann", source_sites=[s], t_max_meV_inv=12., **kw), .02), TPQ=(lambda sp, T, s: eq.run_tpq_dynamical_correlations(sp, [T], source_sites=[s], n_samples=20, t_max_meV_inv=7., **kw), .3))
    for nm, bc, n, vac, T, ask in (("open chain of 7, spin 2 removed", "open", 7, 2, 5., (("Lehmann", 0), ("Lehmann", 3), ("Lehmann", 6), ("TPQ", 3), ("Lehmann", 2))), (f"open chain of 6, spin {v} removed, {T:.1f} K", "open", 6, v, T, (("Lehmann", v+1), ("Lehmann", 5), ("Lehmann", v))), ("ring of 6, no vacancy (control)", "ring", 6, None, 5., (("Lehmann", 3),))):
        act, b = _vdynsub(n, _vdynring(n, 1.4) if bc == "ring" else _vdynchain(n, 1.4), (vac,)); e = _vdynED(len(act), b); sp = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=n, J=1.4, boundary=bc, vacancy_sites=() if vac is None else (vac,)); res = []
        for me, s in ask:
            y = None if s == vac else e.t1([(act.index(s), 1.)], T, .5); r, why, wl = _vdynwarn(lambda: F[me][0](sp, T, s)); told = vac is not None and any(k in m.lower() for m in wl for k in ("vacan", "numbering", "site number"))
            x = None if r is None else float(r.nmr_inv_t1_s_inv[0]); good = (x is None if y is None else x is not None and abs(x/y - 1) < F[me][1]) or told; ok &= good
            res.append(f"{me}, {'empty ' if y is None else ''}site {s}: " + ("right" if good and not told else (why or f"{x:.0f}") + (" (warning)" if told else "") + ("" if y is None else f" (exact {y:.0f})")))
        out.append(f"{nm}: " + ", ".join(res))
    return ok, "1/T1 in 1/s: " + "; ".join(out)

@check("V16-89", "field scan with scan_parameter (default arguments, solvers camps and mps) of planar and custom lattices with a vacancy: a removed spin has no moment, so m/m_sat and the energy are those of the "
       "remaining spins, from my own diagonalisation of the bonds without that site")
def _():
    import numpy as np, equipoise as eq
    rng = _vdynrng(4); out = []; ok = True; S = eq.SpinModelSpec
    m = S(family="triangular_2d", l1=3, l2=2, boundary="cylinder", J=1.1, Jz=.8).to_frustrated_2d_model(); tri = [(b.u, b.v, _vdynM((b.j_xy, b.j_xy, b.j_z), b.dm_vec)) for b in m.bonds]
    while True:  # random graph, vacancy and fields; no level crossing near the fields
        x, v, hs = rng.uniform(.5, 1.5, 9), int(rng.integers(7)), sorted(rng.uniform(.3, 2.2, 2)); gr = [(i, (i+1) % 7, float(x[i])) for i in range(7)] + [(0, 3, float(x[7])), (2, 6, float(x[8]))]
        if all((lambda E: E[1] - E[0])(_vdynED(6, _vdynsub(7, gr, (v,))[1], (0, 0, h)).E) > .1 for h in hs): break
    for nm, sp, n, B, vac, hh in (("triangular 3x2, spin 1 removed", S(family="triangular_2d", l1=3, l2=2, boundary="cylinder", J=1.1, Jz=.8, B_cubic=(0., 0., .45), vacancy_sites=(1,)), 6, tri, (1,), (.45, 1.9)),
                                  (f"random 7-spin graph, spin {v} removed", S(family="custom_spin_lattice", n_sites=7, custom_bonds=gr, B_cubic=(0., 0., .45), vacancy_sites=(v,)), 7, gr, (v,), hs),
                                  ("the graph without a vacancy (control)", S(family="custom_spin_lattice", n_sites=7, custom_bonds=gr[:7], B_cubic=(0., 0., .45)), 7, gr[:7], (), (.3,))):
        act, b = _vdynsub(n, B, vac); e = [_vdynED(len(act), b, (0, 0, h)) for h in hh]; E = [x.E[0] for x in e]; M = [2*sum(x.gs(o[2]) for o in x.S)/len(act) for x in e]; r = eq.scan_parameter(sp, "Bz", [float(h) for h in hh], solvers=["camps", "mps"])["points"]
        for s in ("camps", "mps"):
            o = [p["runs"][s]["observables"] for p in r]; a = [float(x["magnetization_m_over_msat"]) for x in o]; good = all(abs(x - y) < .01 for x, y in zip(a, M)) and all(abs(x["energy"] - y) < .01*abs(y) for x, y in zip(o, E)); ok &= good
            out.append(f"{nm}, {s}: " + ("right" if good else f"m/m_sat {np.round(a, 3).tolist()} (exact {np.round(M, 3).tolist()}), E {np.round([x['energy'] for x in o], 3).tolist()} (exact {np.round(E, 3).tolist()}), '{r[0]['runs'][s]['certificate']['eigenstate_quality'][:4]}'"))
    return ok, "; ".join(out)

@check("V16-90", "parameter scans of a spin-1 chain with solver mps and compute_gap=False: ground energies from my own diagonalisation, with a field along y, with a biquadratic coupling and with a vacancy (refusal ok, except for the control)")
def _():
    import numpy as np, equipoise as eq
    rng = _vdynrng(5); u = rng.uniform(size=4); out = []; ok = True; S = eq.SpinModelSpec; J = 1.2
    ring, open5 = _vdynring(4, J), _vdynchain(5, J); a = (.5 + .5*u[0], .3*u[1])
    for nm, sp, par, val, f, free in (
        ("field along y, scan of D", S(family="spin1_haldane_chain", n_sites=4, boundary="ring", J=J, B_cubic=(0., 1.5, 0.)), "D", (.2, .9), lambda x: _vdynED(4, ring, (0, 1.5, 0), 1., x), True),
        ("random field along y and z, scan of Bz", S(family="spin1_haldane_chain", n_sites=5, boundary="open", J=J, D_aniso=a[1], B_cubic=(0., 1. + a[0], .3)), "Bz", (.2, .8), lambda x: _vdynED(5, open5, (0, 1. + a[0], x), 1., a[1]), True),
        ("spin 1 of an open chain removed, scan of D", S(family="spin1_haldane_chain", n_sites=5, boundary="open", J=J, vacancy_sites=(1,)), "D", (.2, .9), lambda x: _vdynED(4, _vdynsub(5, open5, (1,))[1], (0, 0, 0), 1., x), True),
        ("field along x, scan of D (control)", S(family="spin1_haldane_chain", n_sites=4, boundary="ring", J=J, B_cubic=(1.5, 0., 0.)), "D", (.2, .9), lambda x: _vdynED(4, ring, (1.5, 0, 0), 1., x), False)):
        y = [f(x).E[0] for x in val]; r, why, wl = _vdynwarn(lambda: eq.scan_parameter(sp, par, list(val), solvers=["mps"], compute_gap=False))
        if r is None: ok &= free; out.append(f"{nm}: {why}"); continue
        R = [p["runs"]["mps"] for p in r["points"]]; x = [q["observables"]["energy"] for q in R]; good = all(abs(p - q) < 5e-3*abs(q) for p, q in zip(x, y)); ok &= good
        out.append(f"{nm}: " + ("right" if good else f"E {np.round(x, 3).tolist()} (exact {np.round(y, 3).tolist()}), '{R[0]['certificate']['eigenstate_quality'][:4]}'"))
    return ok, "; ".join(out)

@check("V16-91", "custom_spin_lattice with a vacancy and optimize_1d_ordering=True (a setting that must not change the model): ground energy with ed, camps and mps and internal energy per remaining spin at 6 K with FTLM and TPQ, "
       "from my own diagonalisation of the bonds without that site")
def _():
    import numpy as np, equipoise as eq
    rng = _vdynrng(6); pm = [3, 7, 1, 6, 0, 5, 2, 4]; Js = [1.4, .6, 1.1, .9, 1.6, .5, 1.2]; A = np.array([1., .7, 1.3]); out = []; ok = True
    g1 = [(pm[i], pm[i+1], np.diag(Js[i]*A)) for i in range(7)]; x = rng.uniform(.5, 1.5, 8); pr = [int(i) for i in rng.permutation(7)]; v = int(rng.integers(7)); g2 = [(pr[i], pr[(i+1) % 7], np.diag(x[i]*A)) for i in range(7)] + [(pr[0], pr[3], np.diag(x[7]*A))]
    for nm, n, B, vac, reo in (("scrambled open chain of 8, spin 6 removed", 8, g1, (6,), True), (f"random graph of 7, spin {v} removed", 7, g2, (v,), True), ("the chain, no vacancy (control)", 8, g1, (), True), ("the chain, spin 6 removed, option off (control)", 8, g1, (6,), False)):
        act, b = _vdynsub(n, B, vac); e = _vdynED(len(act), b, (.1, 0, .35)); U = float(e.p(6.)@e.E)/len(act); bad = []
        sp = eq.SpinModelSpec(family="custom_spin_lattice", n_sites=n, custom_bonds=[(i, j, M.tolist()) for i, j, M in B], B_cubic=(.1, 0., .35), vacancy_sites=vac, optimize_1d_ordering=reo)
        for s in ("ed", "camps", "mps"):
            r = eq.run_experiment(sp, solver=s); y = r["observables"]["energy"]
            if not abs(y - e.E[0]) < .01*abs(e.E[0]): bad.append(f"{s} {y:.3f} '{r['certificate']['eigenstate_quality'][:5]}'")
        for s, f in (("FTLM", eq.run_ftlm_thermodynamics), ("TPQ", eq.run_tpq_thermodynamics)):
            y = float(np.ravel(f(sp, [6.]).internal_energy_per_site_meV)[0])
            if not abs(y - U) < .1*abs(U): bad.append(f"U({s}) {y:.3f}")
        ok &= not bad; out.append(f"{nm}: " + (", ".join(bad) + f" (exact E0 {e.E[0]:.3f}, U {U:.3f})" if bad else "right"))
    return ok, "; ".join(out)

@check("V16-92", "spec with Kx, Ky, Kz (Kitaev families) or Jx, Jy, Jz (chain) set, then scan_parameter over K or J, or with_param: either the energy of the model with this K or J on all components (own diagonalisation), or a refusal or a warning that names the components; "
       "the same scan without the components is the control")
def _():
    import numpy as np, equipoise as eq
    rng = _vdynrng(20); out = []; ok = True; k = [float(x) for x in rng.uniform(.4, 1.2, 3)]; hc = _vdynhc(2, 2, False); own = lambda J, K: float(_vdynED(8, [(u, v, J*np.eye(3) + np.diag([K*(a == g) for a in range(3)])) for u, v, g in hc]).E[0])
    kit = dict(l1=2, l2=2, boundary="cylinder"); ch = lambda J, K: float(_vdynED(6, _vdynring(6, K)).E[0])
    for nm, p, kw, J, f0 in (("jkgamma_j3", "K", dict(Kx=.5, Ky=.7, Kz=.9, J=0., **kit), 0., own), ("kitaev_heisenberg", "K", dict(Kx=k[0], Ky=k[1], Kz=k[2], J=.2, **kit), .2, own), ("heisenberg_xyz_chain", "J", dict(Jx=1., Jy=.7, Jz=.5, n_sites=6, boundary="ring"), 0., ch), ("kitaev_heisenberg (control)", "K", dict(K=1., J=.2, **kit), .2, own)):
        sp = eq.SpinModelSpec(family=nm.split()[0], **kw); V = [.5, 2.]; y = [f0(J, v) for v in V]
        for way, f in (("scan", lambda: [q["runs"]["ed"]["observables"]["energy"] for q in eq.scan_parameter(sp, p, V, solvers=["ed"])["points"]]), ("with_param", lambda: [eq.run_experiment(sp.with_param(p, v), solver="ed")["observables"]["energy"] for v in V])):
            x, why, wl = _vdynwarn(f); free = "control" not in nm; told = any(c in m for m in wl for c in (p + "x", "component", "anisotrop")); good = (free and (x is None or told)) or (x is not None and not told and max(abs(a - b) for a, b in zip(x, y)) < 1e-5); ok &= good
            out.append(f"{nm} {way} of {p}: " + (why or f"{', '.join(f'{a:.5f}' for a in x)} (exact {', '.join(f'{a:.5f}' for a in y)})" + (" warning" if told else "")))
    return ok, "energies at 0.5 and 2: " + "; ".join(out)

@check("V16-93", "local_sz of run_experiment (ed, camps, mps) must be attributable to the sites of the input: list in the original numbers (0, None or NaN at a removed spin), or a list of the site numbers next to it; "
       "<S^z> from my own diagonalisation, graphs with a vacancy or with optimize_1d_ordering=True, field with an x component")
def _():
    import numpy as np, equipoise as eq
    rng = _vdynrng(7); pm = [3, 7, 1, 6, 0, 5, 2, 4]; Js = [1.4, .6, 1.1, .9, 1.6, .5, 1.2]; A = np.array([1., 1., .8]); out = []; ok = True; h = (.1, 0., .45)
    g1 = [(pm[i], pm[i+1], _vdynM(Js[i]*A, (0, .2, 0))) for i in range(7)]; x = rng.uniform(.5, 1.5, 7); v = int(rng.integers(1, 6)); g2 = [(i, (i+1) % 7, _vdynM(x[i]*A, (0, .3, 0))) for i in range(7)]
    for nm, n, B, vac, reo in (("chain of 8, spin 6 removed", 8, g1, (6,), False), (f"random ring of 7, spin {v} removed", 7, g2, (v,), False), ("chain of 8, reordered", 8, g1, (), True), ("chain of 8 (control)", 8, g1, (), False)):
        act, b = _vdynsub(n, B, vac); e = _vdynED(len(act), b, h); z = np.zeros(n); z[act] = [e.gs(o[2]) for o in e.S]
        sp = eq.SpinModelSpec(family="custom_spin_lattice", n_sites=n, custom_bonds=[(i, j, M.tolist()) for i, j, M in B], B_cubic=h, vacancy_sites=vac, optimize_1d_ordering=reo); res = []
        for s in ("ed", "camps", "mps"):
            r = eq.run_experiment(sp, solver=s); y = r["observables"].get("local_sz")
            if y is None: ok &= "control" not in nm; res.append(f"{s}: no local_sz"); continue
            y = np.array([np.nan if a is None else float(a) for a in y]); near = lambda a, b: len(a) == len(b) and bool(np.all(abs(np.nan_to_num(a) - b) < .01))
            good = near(y, z) or any(near(y, z[q]) for q in _vdynints(r, len(y)) if min(q) >= 0 and max(q) < n); ok &= good
            res.append(f"{s}: " + ("right" if good else f"{len(y)} values without site numbers" if len(y) < n else f"largest error {abs(y - z).max():.3f}"))
        out.append(f"{nm}: " + ", ".join(res))
    return ok, "; ".join(out)

@check("V16-94", "definition: energy_per_spin is the total energy divided by one number of spins, so the solvers ed, camps and mps, which agree in the energy (own diagonalisation), must agree in energy_per_spin; clusters with vacancies")
def _():
    import numpy as np, equipoise as eq
    rng = _vdynrng(9); S = eq.SpinModelSpec; out = []; ok = True; v = int(rng.integers(8)); A = [1., 1., 1.3]
    m = lambda sp: [(b.u, b.v, _vdynM((b.j_xy, b.j_xy, b.j_z), b.dm_vec)) for b in sp.to_frustrated_2d_model().bonds]; t = dict(family="triangular_2d", l1=3, l2=2, boundary="cylinder", J=1.); k = dict(family="shastry_sutherland_2d", l1=2, l2=1, boundary="cylinder", J=.6, J_prime=1.)
    g = [(i, (i+1) % 7, np.diag(A)) for i in range(7)]; G = dict(family="custom_spin_lattice", n_sites=7, custom_bonds=[(i, j, M.tolist()) for i, j, M in g])
    for nm, d, n, B, vac in (("triangular, 1 vacancy", t, 6, m(S(**t)), (1,)), (f"Shastry-Sutherland, spin {v} removed", k, 8, m(S(**k)), (v,)), ("graph, 1 vacancy", G, 7, g, (4,)), ("graph, no vacancy (control)", G, 7, g, ())):
        act, b = _vdynsub(n, B, vac); E = _vdynED(len(act), b).E[0]; o = {s: eq.run_experiment(S(**d, vacancy_sites=vac), solver=s)["observables"] for s in ("ed", "camps", "mps")}
        q = {s: x["energy"]/x["energy_per_spin"] for s, x in o.items()}; good = all(abs(x["energy"] - E) < .01*abs(E) for x in o.values()) and any(all(abs(x - z) < .01 for x in q.values()) for z in (n, len(act))); ok &= good
        out.append(f"{nm}: E = {E:.3f}, divided by " + ", ".join(f"{x:.2f} ({s})" for s, x in q.items()))
    return ok, "; ".join(out)

@check("V16-95", "gap of ferromagnetic Kitaev clusters with 12 spins (2x3 torus and 2x3 cylinder) for several values of seed, CAMPS with default settings: the lowest level is degenerate, gap 0, from my own block Lanczos; error below 1e-3 |E0| or a warning about the gap. Control: 2x2 cylinder, J = -1, K = 0.5, right gap without a warning")
def _():
    import numpy as np
    rng = _vdynrng(17); out = []; ok = True
    for bc, l2, J, K, seeds in (("torus", 3, 0., -1., (0, 3, int(rng.integers(10, 1000)))), ("cylinder", 3, 0., -1., (6, int(rng.integers(10, 1000)))), ("cylinder", 2, -1., .5, (0,))):
        e = _vdynlow(4*l2, [(u, v, [J + K*(a == g) for a in range(3)]) for u, v, g in _vdynhc(2, l2, bc == "torus")], k=2); g0 = max(0., e[1] - e[0]); x = []
        for s in seeds: (o, q), _, wl = _vdynwarn(lambda: _vdyncamps(2, l2, bc, J, K, seed=s)); told = any("gap" in m.lower() for m in wl); good = told if J == 0 and told else abs(float(o["gap"]) - g0) < 1e-3*abs(e[0]) and not told; ok &= good; x.append(f"seed {s} {float(o['gap']):.4f} '{q}'" + (" (warning)" if told else ""))
        out.append(f"2x{l2} {bc}{' (control)' if J else ''}: {', '.join(x)} (exact {g0:.4f})")
    return ok, "gap " + "; ".join(out)

@check("V16-96", "J-K model and Shastry-Sutherland torus with all couplings times s (another energy unit): gap/s and the label must not depend on s; gap from my own diagonalisation (8 spins, 2 %); the dimer state of energy -0.375 J per spin is not the ground state "
       "at J'/J = 0.685 (own block Lanczos, 16 spins) and must not be called 'high' or 'exact'")
def _():
    import numpy as np, equipoise as eq
    rng = _vdynrng(16); out = []; ok = True; s1 = float(10**rng.uniform(-6, -4))
    for l1, l2, bc, J, K, s, seeds in ((2, 2, "cylinder", -1., .5, 1e-4, 3), (2, 2, "cylinder", .8, -1., s1, 2), (2, 2, "torus", -1., .6, 1e-5, 2), (2, 2, "cylinder", -1., .5, 1., 1)):
        M = _vdynjk(J, K); e = _vdynED(8, [(u, v, M[g]) for u, v, g in _vdynhc(l1, l2, bc == "torus")]).E; g0 = e[1] - e[0]
        r = [_vdyncamps(l1, l2, bc, J*s, K*s, seed=k) for k in range(seeds)]; x = [float(o["gap"])/s for o, q in r]; bad = sum(not abs(y - g0) < .02*g0 + 1e-4 for y in x); ok &= not bad
        out.append(f"{bc} J = {J*s:.1e}, K = {K*s:.1e}{' (control)' if s == 1 else ''}: gap/s {', '.join(f'{y:.4f}' for y in x)} (exact {g0:.4f}), label {', '.join(sorted({q for o, q in r}))}")
    f = eq.SpinModelSpec(family="shastry_sutherland_2d", l1=2, l2=2, boundary="torus", J=1., J_prime=.685).to_frustrated_2d_model(); e0 = _vdynlow(16, [(b.u, b.v, (b.j_z,)*3) for b in f.bonds], k=1, tol=1e-6)[0]
    r = eq.run_experiment(eq.SpinModelSpec(family="shastry_sutherland_2d", l1=2, l2=2, boundary="torus", J=1e-4, J_prime=.685e-4), solver="camps", seed=2); x = r["observables"]["energy"]*1e4; q = r["certificate"]["eigenstate_quality"].split(" ")[0]
    ok &= abs(x/e0 - 1) < 1e-3 or q not in ("high", "exact"); return ok, "; ".join(out) + f"; Shastry-Sutherland J = 1e-4: E/(N s) {x/16:.6f} (exact {e0/16:.6f}) label {q}"

@check("V16-97", "flag gap_is_upper_bound of CAMPS runs that are not converged (few bond states, 3 sweeps) for 8 spins of the J-K-Gamma model: where it is True the reported gap must not lie below the true gap from my own diagonalisation (1 % allowed)")
def _():
    rng = _vdynrng(18); out = []; ok = True; J3, G3 = float(rng.uniform(.5, .9)), float(rng.uniform(.3, .5))
    for bc, J, K, G, chi in (("torus", .7, -1., .35, 4), ("cylinder", .7, -1., .35, 3), ("cylinder", J3, -1., G3, 3), ("cylinder", -1., .5, 0., 16)):
        M = _vdynjk(J, K, G); e = _vdynED(8, [(u, v, M[g]) for u, v, g in _vdynhc(2, 2, bc == "torus")]).E; g0 = e[1] - e[0]; o, q = _vdyncamps(2, 2, bc, J, K, G, seed=0, **({} if chi == 16 else dict(chi_max=chi, n_sweeps=3))); x = float(o["gap"]); fl = bool(o.get("gap_is_upper_bound"))
        good = (x > .99*g0 or not fl) if chi < 16 else abs(x/g0 - 1) < .02; ok &= good; out.append(f"{bc} J = {J:.2f}, Gamma = {G:.2f}, chi {chi}{' (control)' if chi == 16 else ''}: gap {x:.4f} (exact {g0:.4f}), flag {fl}, '{q}'")
    return ok, "; ".join(out)

@check("V16-98", "Shastry-Sutherland torus with 16 spins at J'/J = 0.685, transverse field or 2 % XY anisotropy: the singlet ground state of the isotropic cluster (own block Lanczos) keeps its energy in both cases, so this energy is an upper bound of the exact one. "
       "An energy more than 0.1 % above it must not be called 'high' or 'exact'. The dimer state at J'/J = 0.6 is the control: right energy and 'high' or 'exact'")
def _():
    import numpy as np, equipoise as eq
    rng = _vdynrng(19); out = []; ok = True; u, h2 = float(rng.uniform(0, 2*math.pi)), float(rng.uniform(.03, .15)); S = lambda r, **k: eq.SpinModelSpec(family="shastry_sutherland_2d", l1=2, l2=2, boundary="torus", J=1., J_prime=r, **k)
    f = S(.685).to_frustrated_2d_model(); bd = lambda a: [(b.u, b.v, (b.j_z*(1 + a), b.j_z*(1 - a), b.j_z)) for b in f.bonds]; e1 = _vdynlow(16, bd(0.), k=1, tol=1e-6)[0]
    for nm, sp, e0 in ((f"field {h2:.2f} in the xy plane", S(.685, B_cubic=(h2*math.cos(u), h2*math.sin(u), 0.)), e1), ("2 % XY anisotropy", eq.CrystalSpinGraph(16, [(a, b, np.diag(J)) for a, b, J in bd(.02)], site_positions=np.array(f.site_positions)).to_spec(), e1), ("J'/J = 0.6, no field (control, exact dimer state)", S(.6), -6.)):
        R = eq.run_experiment(sp, solver="camps", seed=2); x = R["observables"]["energy"]; q = R["certificate"]["eigenstate_quality"].split(" ")[0]; good = (x < e0 + 1e-3*abs(e0) and (e0 != -6. or q in ("high", "exact"))) or (e0 != -6. and q not in ("high", "exact")); ok &= bool(good)
        out.append(f"{nm}: E/N {x/16:.6f} (exact {'at most ' if e0 != -6. else ''}{e0/16:.6f}) '{q}'")
    return ok, "; ".join(out)

@check("V16-99", "Kitaev model on the 3x3 torus (18 spins) with unequal couplings, solver camps: an energy more than 0.1 % above my own energy (Lanczos in sectors with fixed plaquette and loop signs, an upper bound of the exact ground energy) must not carry the label 'high' or 'exact' (finding the lower energy is right as well). Couplings for which the solver finds the ground state are the control")
def _():
    import equipoise as eq
    out = []; ok = True; u = _vdynrng(33).uniform(.6, .9, 2)
    for K, seeds in (((-1., -.6, -.8), (1, 8)), ((-1., -float(u[0]), -float(u[1])), (1,)), ((-.7, -1., -.8), (0,))):
        E0 = min(_vdynkit(3, K, s) for s in ((1, -1), (-1, 1), (-1, -1))); res = []
        for s in seeds:
            r = eq.run_experiment(eq.SpinModelSpec(family="kitaev_honeycomb", l1=3, l2=3, boundary="torus", Kx=K[0], Ky=K[1], Kz=K[2]), solver="camps", seed=s, compute_gap=False); e = r["observables"]["energy"]; lab = r["certificate"]["eigenstate_quality"].split(" ")[0]
            ok &= bool(e < E0 + 1e-3*abs(E0) or (e == e and lab not in ("high", "exact"))) and (K[0] == -1. or (abs(e - E0) < 1e-3*abs(E0) and not lab.startswith("meta"))); res.append(f"{e:.4f} '{lab}'")
        out.append(f"K = ({K[0]:.2f}, {K[1]:.2f}, {K[2]:.2f}){'' if K[0] == -1. else ' (control)'}: {', '.join(res)} (own {E0:.4f})")
    return ok, "E " + "; ".join(out)

@check("V16-100", "layer-resolved field on a Hubbard bilayer (2 sites per layer, own Fock-space diagonalisation) and on a trilayer with U = 0 (own sum over the occupation numbers of the one-electron levels): "
       "internal energy per orbital of run_fermion_ftlm_thermodynamics for a fixed electron number and in the grand canonical ensemble")
def _():
    import numpy as np, equipoise as eq
    from equipoise.multilayer_hubbard import MultilayerHubbardModel as M
    rng = _vdynrng(3); u = rng.uniform(size=5); T = [5., 15., 60.]; out = []; ok = True
    for nm, L, t, tp, U, f in (("bilayer, fields (0.7, 0.2)", 2, .9, .35, 3., (.7, .2)), ("random bilayer", 2, .6 + .5*u[0], .2 + .4*u[1], 1. + 3*u[2], (.4 + .6*u[3], -.3*u[4])), ("trilayer, U = 0, fields (0, 1, 0)", 3, .8, .4, 0., (0., 1., 0.)),
                               ("equal fields (control)", 2, .9, .35, 3., (.7, .7)), ("no field (control)", 2, .9, .35, 3., (0., 0.))):
        n = 2*L; hop = [(2*l, 2*l+1, t) for l in range(L)] + [(2*l+x, 2*l+2+x, tp) for l in range(L-1) for x in (0, 1)]; h = np.repeat(f, 2)
        if U: lev = _vdynhub(n, hop, U, h)
        else:
            K = np.zeros((n, n))
            for i, j, a in hop: K[i, j] = K[j, i] = -a
            e = np.concatenate([np.linalg.eigvalsh(K - s*.5*np.diag(h)) for s in (1, -1)]); b = np.arange(4**n)[:, None] >> np.arange(2*n) & 1; lev = [(m, (b@e)[b.sum(1) == m]) for m in range(2*n+1)]
        m = M(lx=2, ly=1, n_layers=L, bc_x="open", t=t, t_perp=tp, U=U, J_perp=0., n_up=L, n_down=L, layer_fields=f)
        for ens in ("canonical_n", "grand_canonical"):
            x = np.asarray(eq.run_fermion_ftlm_thermodynamics(m, np.array(T), ensemble=ens).internal_energy_per_orbital_meV); y = np.array([_vdynhubT(lev, n, a, ens[0] == "g") for a in T])/n; d = float(abs(x - y).max()); ok &= d < 2e-3
            out.append(f"{nm}, {ens}: {np.round(x, 4).tolist()} (exact {np.round(y, 4).tolist()})" if d >= 2e-3 else f"{nm}, {ens}: right")
    return ok, "U per orbital in meV at 5, 15, 60 K: " + "; ".join(out)

@check("V16-101", "run_tpq_thermodynamics with ensemble='mtpq', C++ and Python: a custom observable <S_0z S_1z>, the magnetization and the susceptibility are either not reported (NaN, None) or lie within 30 % and 5 error bars of my own exact canonical values; 0 +- 0 is no result. ensemble='ctpq' is the control")
def _():
    import numpy as np, equipoise as eq
    from equipoise.camps import PauliSumTable
    rng = _vdynrng(21); out = []; ok = True; j, z, h = (float(x) for x in (rng.uniform(.8, 1.5), rng.uniform(1.2, 1.8), rng.uniform(.4, .9)))
    for n, J, Jz, hz in ((8, 1., 1.4, .6), (7, j, z, h)):
        e = _vdynED(n, _vdynring(n, np.array([J, J, Jz])), h=(0, 0, hz)); T = [4., 12.]; A = e.S[0][2]@e.S[1][2]; ev = lambda X, t: float((e.p(t)@np.diag(e.U.conj().T@X@e.U)).real); zz = [ev(A, t) for t in T]; mz = [2*ev(e.S[0][2], t) for t in T]
        sp = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=n, boundary="periodic", Jx=J, Jy=J, Jz=Jz, hz=hz)
        for ens, cpp in (("mtpq", True), ("mtpq", False), ("ctpq", True)):
            r, why, wl = _vdynwarn(lambda: eq.run_tpq_thermodynamics(sp, T, ensemble=ens, use_cpp=cpp, compute_susceptibility=False, n_samples=20, seed=1, custom_observables={"zz": PauliSumTable.from_terms(n, [(.25, [(0, "z"), (1, "z")])])})); tag = f"{n} spins {ens} {'C++' if cpp else 'Python'}: "
            if r is None: ok &= ens == "mtpq"; out.append(tag + why); continue
            m = r.magnetization_per_site_muB; m = None if m is None else np.asarray(m)[:, 2]; o = (r.custom_observables_mean or {}).get("zz"); oe = (r.custom_observables_err or {}).get("zz"); c = r.chi_iso_emu_per_mol; bad = []
            for nm, x, dx, y in (("<SzSz>", o, oe, zz), ("M", m, None, mz), ("chi", c, r.chi_iso_err_emu_per_mol, None)):
                if x is None or not np.isfinite(np.asarray(x, float)).any(): bad += [f"{nm} not reported"] if ens == "ctpq" and nm != "chi" else []; continue
                x = np.asarray(x, float); dx = np.zeros(2) if dx is None else np.nan_to_num(np.asarray(dx, float)); w = (x != 0) if y is None else abs(x - y) < .3*abs(np.array(y)) + 5*dx
                if not w.all(): bad.append(f"{nm} = {x[0]:.3g}, {x[1]:.3g}" + ("" if y is None else f" (exact {y[0]:.4f}, {y[1]:.4f})"))
            ok &= not bad; out.append(tag + (", ".join(bad) or "right or not reported"))
    return ok, "; ".join(out)

@check("V16-102", "run_fermion_tpq_thermodynamics(ensemble='mtpq') for Hubbard rings without the C++ extension: a result called 'mtpq' must contain the mTPQ energies (as the C++ route does), or the call is refused, warned or labelled ctpq (no refusal for the C++ route when the extension is there)")
def _():
    import dataclasses, numpy as np, equipoise as eq
    from equipoise.lab import HAS_CPP
    out = []; ok = True; u = float(_vdynrng(32).uniform(2., 6.))
    for n, U in ((4, 4.), (6, u)):
        m = eq.SpinModelSpec(family="hubbard_1d", n_sites=n, U=U, t=1., n_up=n//2, n_down=n//2).to_fermionic_model()
        for cpp in (True, False):
            r, why, wl = _vdynwarn(lambda: eq.run_fermion_tpq_thermodynamics(m, [40., 80.], ensemble="mtpq", n_samples=4, use_cpp=cpp, exact_dim_threshold=8)); tag = f"{n} sites, use_cpp={cpp}: "
            if r is None: ok &= not (cpp and HAS_CPP); out.append(tag + why); continue
            have = [f.name for f in dataclasses.fields(r) if "mtpq" in f.name and getattr(r, f.name) is not None]; good = bool(have) or "mtpq" not in str(r.method_used) or (bool(wl) and not cpp); ok &= good; out.append(tag + f"method_used '{r.method_used}', {len(have)} mTPQ fields filled, {len(wl)} warnings")
    return ok, "; ".join(out)

@check("V16-103", "ensemble_equivalence_audit for Heisenberg rings with too few mTPQ steps: energies of the two routes that differ by several % of J are 'not consistent', and the verdict must be the same when J and T are divided by the same factor (another unit)")
def _():
    import equipoise as eq
    rng = _vdynrng(22); out = []; ok = True; s1 = float(10**rng.uniform(-3, -2))
    for n, J, m, k in ((8, 1., 3, 0), (8, .005, 3, 0), (6, 1., 2, 1), (6, s1, 2, 1)):
        sp = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=n, boundary="periodic", J=J); a = eq.run_tpq_thermodynamics(sp, [23.2*J, 9.3*J], ensemble="both", mtpq_max_steps=m, n_deflate=0, n_samples=40, seed=k).ensemble_equivalence_audit
        d = a["ctpq_vs_mtpq_legendre_max_du_meV"]/J; v = a["ctpq_vs_mtpq_legendre_consistent"]; ok &= d < .005 or not v; out.append(f"{n} spins, J = {J:.2g} meV{' (control)' if J == 1 else ''}: dU = {100*d:.1f} % of J, consistent = {v}")
    a = eq.run_tpq_thermodynamics(eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=8, boundary="periodic", J=1.), [23.2, 9.3], ensemble="both", mtpq_max_steps=300, n_deflate=0, n_samples=8, seed=0).ensemble_equivalence_audit; v = a["ctpq_vs_mtpq_legendre_consistent"]
    return ok and v, "; ".join(out) + f"; 300 steps (control): dU = {100*a['ctpq_vs_mtpq_legendre_max_du_meV']:.0e} % of J, consistent = {v}"

# ==================== V16-104 to V16-127: superconducting state: BdG, stiffness, BKT, Raman, NMR, nonlinear Eliashberg

def _vbdgrng(k):
    import numpy as np
    return np.random.default_rng([int(os.environ.get("AUDIT_SEED", "16")), k])

def _vbdgbz(n1, n2=None):
    import numpy as np
    return np.meshgrid(2*np.pi*np.arange(n1)/n1, 2*np.pi*np.arange(n2 or n1)/(n2 or n1), indexing="ij")

def _vbdgband(tp, x, y):
    """square lattice, t = 1: energy, velocities, second derivatives"""
    import numpy as np
    a, b, c, d = np.cos(x), np.cos(y), np.sin(x), np.sin(y); return -2*(a+b) - 4*tp*a*b, 2*c + 4*tp*c*b, 2*d + 4*tp*a*d, 2*a + 4*tp*a*b, 2*b + 4*tp*a*b

def _vbdgd(D):
    import numpy as np
    return lambda x, y: D*(np.cos(x) - np.cos(y))/2

def _vbdgs(D): return lambda x, y: D + 0*x

def _vbdgbis(f, a, b, n=46):
    """zero of f, f > 0 on the left"""
    for _ in range(n):
        c = (a+b)/2
        if f(c) > 0: a = c
        else: b = c
    return (a+b)/2

def _vbdgJ(f, kT, mu, tp, mesh=None, N=700):
    """own phase stiffness J_xx, J_yy of the one-band lattice for the gap f(kx, ky): on the given mesh, or converged (N x N midpoints in one quadrant)"""
    import numpy as np
    k = np.pi*(np.arange(N)+.5)/N; x, y = _vbdgbz(*mesh) if mesh else np.meshgrid(k, k, indexing="ij"); e, vx, vy, mx, my = _vbdgband(tp, x, y)
    E = np.sqrt((e-mu)**2 + abs(f(x, y))**2 + 1e-300); n = 1 - (e-mu)/E*np.tanh(E/2/kT); m = .25/kT/np.cosh(np.minimum(E/2/kT, 300))**2
    return float((.25*mx*n - .5*vx**2*m).mean()), float((.25*my*n - .5*vy**2*m).mean())

def _vbdgpearl(J): return (1.054571817e-34)**2/(2*4e-7*math.pi*1.602176634e-19**2*J*1.602176634e-19)*1e10  # Angstrom, J in eV: hbar^2/(2 mu0 e^2 J)

def _vbdgw(tp=-.2, t=1., n=1, tz=0.):
    from equipoise import fluctuation_pairing as p
    return p.layered_stack_wannier(n_layers=n, t=t, t_prime=tp*t, t_perp=tz*t)

def _vbdgfix(f, mesh, kT, w=None, **kw):
    """state with a given gap function"""
    import numpy as np
    from equipoise import superconducting_nambu as s
    x, y = _vbdgbz(*mesh); return s.run_nambu_bdg(w or _vbdgw(), None, kT=kT, nk=mesh, pairing_source="fixed_gap", fixed_delta_k=(f(x, y)*np.ones_like(x))[..., None, None] + 0j, **kw)

def _vbdgwb(n, hops):
    """WannierTightBinding from hops (a, b, (R1, R2), t), Hermitian partners added; (a, a, (0, 0), e/2) is a site energy e"""
    import numpy as np
    from equipoise.abinitio import WannierTightBinding
    H = {(0, 0): np.zeros((n, n), complex)}
    for a, b, R, t in hops:
        for r, x, y in ((tuple(R), a, b), ((-R[0], -R[1]), b, a)): H.setdefault(r, np.zeros((n, n), complex))[x, y] += t
    k = sorted(H); return WannierTightBinding(num_wann=n, r_vectors=np.array([(a, b, 0) for a, b in k]), ndegen=np.ones(len(k), int), h_r_meV=np.array([H[x] for x in k]), orbital_site_indices=list(range(n)), orbital_labels=[f"o{i}" for i in range(n)])

def _vbdgtry(fn):
    """(value or None, [warnings of the result and of the warnings module], reason of the refusal)"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: r = fn(); no = ""
        except (ValueError, RuntimeError, NotImplementedError, TypeError) as e:
            if isinstance(e, TypeError) and "required" not in str(e): raise   # an argument that was made obligatory is a refusal, any other TypeError is not
            r, no = None, f"refused ({type(e).__name__}: {str(e)[:60]})"
    own = r.get("warnings", []) if isinstance(r, dict) else getattr(r, "warnings", [])
    return r, [str(x) for x in own or []] + [str(x.message) for x in w if not issubclass(x.category, (DeprecationWarning, ResourceWarning)) and " encountered in " not in str(x.message)], no   # NumPy's own "overflow encountered in ..." tells the user nothing

def _vbdgkey(w):
    import re
    return {re.sub(r"[-+0-9.e]+", "#", x) for x in w}   # warning texts without their numbers: a text that also comes in the control case tells the user nothing

def _vbdgnum(v):
    try: return float(v)
    except (TypeError, ValueError): return float("nan")

def _vbdgkag(): return [(0, 1, (0, 0), -1.), (0, 1, (-1, 0), -1.), (0, 2, (0, 0), -1.), (0, 2, (0, -1), -1.), (1, 2, (0, 0), -1.), (1, 2, (1, -1), -1.)]

def _vbdgJkern(n, bonds, U=0.):
    """on-site U and exchange J on bonds (a, b, R, J); singlet attraction 3J/4 per bond"""
    from equipoise import fluctuation_pairing as p
    K = p.hubbard_kernel(list(range(n)), U=U); return p.with_intersite_terms(K, exchange_bonds=bonds, exchange_origin="independent_exchange") if bonds else K

def _vbdgbkt(f, Ti, mu, tp, cal=None, N=300):
    """own T_BKT/T_inst: separable gap f, coupling from T_inst (on the mesh cal, or converged), gap equation and stiffness converged"""
    import numpy as np
    def sus(mesh):
        k = np.pi*(np.arange(N)+.5)/N; x, y = _vbdgbz(mesh) if mesh else np.meshgrid(k, k, indexing="ij"); xi = _vbdgband(tp, x, y)[0] - mu; g = f(x, y)
        return lambda D, T: float((lambda E: (g*g*np.tanh(E/2/T)/2/E).mean())(np.sqrt(xi**2 + (D*g)**2) + 1e-200))
    w0 = sus(cal)(0., Ti); W = sus(None)
    def g(r): D = _vbdgbis(lambda d: W(d, r*Ti) - w0, 0., 6*Ti, 28); return math.pi/4*sum(_vbdgJ(lambda x, y: D*f(x, y), r*Ti, mu, tp, N=N)) - r*Ti
    return _vbdgbis(g, .3, 1.2, 13)

def _vbdgocc(e, D, m, T):
    import numpy as np
    E = np.sqrt((e-m)**2 + D*D + 1e-300); return float((1 - (e-m)/E*np.tanh(E/2/T)).mean())

def _vbdggap(tp, U, T, n, nk, v=1., rpa=False):
    """own largest gap at density n on the mesh nk x nk. U < 0 (bare): one-parameter BCS equation. rpa: static spin and charge fluctuation exchange of the repulsive U, d_x2-y2 solution, Anderson iteration"""
    import numpy as np
    x, y = _vbdgbz(nk); e = _vbdgband(tp, x, y)[0]; mu = lambda D, a=-9., b=9.: _vbdgbis(lambda m: n - _vbdgocc(e, D, m, T), a, b)
    if not rpa:
        def g(D): E = np.sqrt((e-mu(D))**2 + D*D); return -U*v*float((np.tanh(E/2/T)/2/E).mean()) - 1
        return _vbdgbis(g, 1e-7, abs(U*v))
    m = mu(0*x); f = .5*(1 - np.tanh((e-m)/2/T)); c = np.zeros((nk, nk))
    for i in range(nk):
        for j in range(nk): d = e - np.roll(e, (-i, -j), (0, 1)); z = abs(d) < 1e-9; c[i, j] = np.where(z, f*(1-f)/T, (np.roll(f, (-i, -j), (0, 1)) - f)/np.where(z, 1, d)).mean()
    V = np.fft.fft2(v*(U + 1.5*U*U*c/(1-U*c) - .5*U*U*c/(1+U*c))); m0 = m
    for amp, lim in ((1., .3), (4., .15), (2., .05)):   # the normal state is a solution too: start again if the iteration falls onto it
        m = m0; D = amp*T*(np.cos(x) - np.cos(y)); xs = []; rs = []
        for _ in range(600):
            m = mu(D, m-1, m+1); E = np.sqrt((e-m)**2 + D*D + 1e-300); r = -np.fft.ifft2(V*np.fft.fft2(D/2/E*np.tanh(E/2/T))).real/nk**2 - D; r = (r - r.T)/2
            if abs(D).max() < .02*T or abs(r).max() < 1e-9: break
            xs = xs[-7:] + [D.ravel()]; rs = rs[-7:] + [r.ravel()]; st = .2*r
            if len(rs) > 1: dR, dX = (np.array([q[-1] - a for a in q[:-1]]).T for q in (rs, xs)); st = st - ((dX + .2*dR)@np.linalg.lstsq(dR, rs[-1], rcond=1e-9)[0]).reshape(nk, nk)
            D = D + st*min(1., lim*abs(D).max()/abs(st).max())
        if abs(D).max() > .02*T and abs(r).max() < 1e-9: return float(abs(D).max())
    return float("nan")

def _vbdgstiff(n, hops, bonds, mesh, kT, mu):
    """own mean-field state and stiffness: Omega(phase twist q, phases of all pairing amplitudes) for pairing bonds (a, b, R, g > 0), Hessian by finite differences, all phases relaxed; returns gap, J relaxed, J with fixed gap"""
    import numpy as np
    k = np.stack(_vbdgbz(*mesh), -1).reshape(-1, 2); I = np.eye(n)
    def add(o, a, b, f): o[:, a, b] += f; o[:, b, a] += f.conj()
    def H(q, s):
        o = np.zeros((len(k), n, n), complex)
        for a, b, R, t in hops: add(o, a, b, t*np.exp(1j*((s*k + q)@np.array(R, float))))
        return o - mu*I
    B = [np.zeros((len(k), n, n), complex) for _ in bonds]; on = [a == b and tuple(R) == (0, 0) for a, b, R, g in bonds]; W = np.array([(1. if z else 2.)/b[3] for z, b in zip(on, bonds)])
    for z, o, (a, b, R, g) in zip(on, B, bonds): add(o, a, b, (.5 if z else 1.)*np.exp(1j*(k@np.array(R, float))))
    def om(q, d, new=False):
        A, C = H(np.asarray(q)/2, 1), H(np.asarray(q)/2, -1); D = sum(x*b for x, b in zip(d, B)); X = np.block([[A, D], [D.conj().swapaxes(1, 2), -C.swapaxes(1, 2)]])
        if new: E, V = np.linalg.eigh(X); F = np.einsum("kaw,kbw,kw->kab", V[:, :n], V[:, n:].conj(), 1/(1 + np.exp(np.clip(E/kT, -600, 600)))); return np.array([-np.vdot(b, F).real/len(k) for b in B])/W
        return float((np.trace(C, axis1=1, axis2=2).real - kT*np.logaddexp(0, -np.linalg.eigvalsh(X)/kT).sum(1)).mean() + (W*abs(d)**2).sum())
    d = np.full(len(B), .5)
    for i in range(800):
        e = om((0, 0), d, True); r = abs(e - d).max(); d = e if i % 2 else .2*d + .8*e
        if r < 1e-11: break
    m = 2 + len(B); G = lambda v: om(v[:2], d + 1j*v[2:]) - g0; g0 = 0.; g0 = G(np.zeros(m))
    def hess(h):  # Omega is even in v (time reversal)
        E = h*np.eye(m); f = [G(x) for x in E]; return np.array([[(G(E[i] + E[j]) - f[i] - f[j])/h/h if i != j else 2*f[i]/h/h for j in range(m)] for i in range(m)])
    Q = (4*hess(.01) - hess(.02))/3; w, u = np.linalg.eigh(Q[2:, 2:]); z = abs(w) > 1e-5*abs(w).max(); P = (u[:, z]/w[z])@u[:, z].T; J = Q[:2, :2] - Q[:2, 2:]@P@Q[2:, :2]
    return float(abs(sum(x*b for x, b in zip(d, B))).max()), J, Q[:2, :2]

def _vbdgraman(n, hops, A, pos, mesh, kT, mu, D, om, eta):
    """own unscreened Raman intensities (A1g, B1g, B2g), integrated over om: second derivatives of H(k) with respect to Cartesian k, sites at their true positions; only ratios are used"""
    import numpy as np
    A = np.array(A, float); k = np.stack(_vbdgbz(*mesh), -1).reshape(-1, 2)@np.linalg.inv(A).T; r = np.array(pos, float)@A; N = len(k); H = np.zeros((4, 2, N, n, n), complex)
    for a, b, R, t in hops:
        for x, y, S in ((a, b, R), (b, a, (-R[0], -R[1]))):
            d = np.array(S, float)@A + r[y] - r[x]
            for i, sg in enumerate((1, -1)):
                f = t*np.exp(1j*sg*(k@d))
                for j, c in enumerate((1., -d[0]**2, -d[1]**2, -d[0]*d[1])): H[j, i, :, x, y] += c*f
    I = np.eye(n); T = lambda m: m.swapaxes(1, 2); Z = np.zeros((N, n, n)); X = np.block([[H[0, 0] - mu*I, D*I + Z], [D*I + Z, -T(H[0, 1] - mu*I)]]); E, W = np.linalg.eigh(X); f = 1/(1 + np.exp(np.clip(E/kT, -600, 600))); out = []
    dE = E[:, None, :] - E[:, :, None]; dF = f[:, :, None] - f[:, None, :]; z = dF > 1e-12; L = lambda e: np.trapezoid(eta/((om[:, None] - e)**2 + eta**2), om, axis=0) if hasattr(np, "trapezoid") else np.trapz(eta/((om[:, None] - e)**2 + eta**2), om, axis=0); e = dE[z]; wt = L(e) - L(-e)
    for g in ((H[1] + H[2])/2, (H[1] - H[2])/2, H[3]): M = np.conj(T(W))@np.block([[g[0], Z], [Z, -T(g[1])]])@W; out.append(float(((abs(M)**2*dF)[z]*wt).sum()))
    return out[0]/(out[1] + out[2]), out[1]/(out[1] + out[2])

def _vbdgramantest(cases):
    """package against own: A1g/(B1g + B2g) within 5 %, B1g/(B1g + B2g) within 0.03; the last flag of a case says whether a warning or a refusal is accepted (True) or not allowed (False)"""
    import numpy as np
    from equipoise import superconducting_nambu as s
    out = []; ok = True
    for nm, n, hops, A, pos, mesh, mu, D, may in cases:
        b = s.run_nambu_bdg(_vbdgwb(n, hops), None, kT=.07, nk=mesh, mu=mu, pairing_source="fixed_gap", fixed_delta_k=np.broadcast_to(D*np.eye(n) + 0j, (*mesh, n, n)).copy(), energy_unit="eV")
        r, w, no = _vbdgtry(lambda: s.compute_superconducting_electronic_raman(b, eta=.1, n_omega=61, omega_max=4*D)); told = bool(no or w); ex = _vbdgraman(n, hops, A, pos, mesh, .07, mu, D, np.linspace(0, 4*D, 61), .1)
        I = [float(np.sum(r.chi_imag_unscreened[c][1:]) - r.chi_imag_unscreened[c][-1]/2) for c in ("A1g", "B1g", "B2g")] if r is not None else [math.nan]*3; q = (I[0]/(I[1] + I[2]), I[1]/(I[1] + I[2])); good = abs(q[0]/ex[0] - 1) < .05 and abs(q[1] - ex[1]) < .03; ok &= good or told if may else good and not told
        out.append(f"{nm}, mesh {mesh[0]}x{mesh[1]}: " + (no or f"A1g/(B1g+B2g) {q[0]:.4f}, B1g share {q[1]:.3f}{' (warned)' if w else ''}") + f" (exact {ex[0]:.4f}, {ex[1]:.3f})")
    return ok, "; ".join(out)

def _vbdgtri(a=1., b=1., c=1.): return [(0, 0, (1, 0), -a), (0, 0, (0, 1), -b), (0, 0, (-1, 1), -c)]

def _vbdgel(lam, Om, T, n):
    """own isotropic Eliashberg equations for an Einstein phonon on 2n Matsubara frequencies: (largest linear eigenvalue, gap at the lowest frequency)"""
    import numpy as np
    w = (2*np.arange(-n, n) + 1)*np.pi*T; K = np.pi*T*lam*Om**2/(Om**2 + (w[:, None] - w[None])**2); Z = 1 + (K@np.sign(w))/w; e = float(np.linalg.eigvals(K/abs(w)[None]/Z[:, None]).real.max())
    if e <= 1: return e, 0.
    rt = lambda D: np.sqrt(w*w + D*D); G = lambda D: (K@(D/rt(D)))/(1 + (K@(w/rt(D)))/w); D = np.full(2*n, .6*Om)   # monotone iteration from above, then Newton
    for i in range(20000):
        N = G(D); r = abs(N - D).max(); D = N
        if r < 1e-4*N[n]: break
    for _ in range(8): J = np.array([(G(D + 1e-6*x) - G(D - 1e-6*x))/2e-6 for x in np.eye(2*n)]).T; D = D + np.linalg.solve(np.eye(2*n) - J, G(D) - D)
    return e, float(D[n]) if abs(G(D) - D).max() < 1e-9 else math.nan

def _vbdgdidv(V, D, kT, eta, mu, mun, tp, N=300):
    """own dI/dV at voltage V of an isotropic gap (chemical potential mu) over that of the normal state (mun), Gaussian broadening exp(-(x/eta)^2) and thermal factor -f'"""
    import numpy as np
    k = np.pi*(np.arange(N)+.5)/N; x, y = np.meshgrid(k, k, indexing="ij"); e = _vbdgband(tp, x, y)[0].ravel(); xi = e - mu; E = np.sqrt(xi**2 + D*D); u = .5*(1 + xi/E); g = np.linspace(-12, 12, 6001)*max(kT, eta); h = np.exp(-(g/eta)**2); h = np.convolve(h/h.sum(), 1/np.cosh(np.clip(g/2/kT, -300, 300))**2, "same")
    return float((u*np.interp(V - E, g, h, 0., 0.) + (1-u)*np.interp(V + E, g, h, 0., 0.)).mean()/np.interp(V - e + mun, g, h, 0., 0.).mean())

def _vbdghs(f, kT, mu, mun, tp, eta, N=500):
    """own local 1/T1 ratio (gap f(kx, ky) over normal state): int -f' (N^2 + M^2) / int -f' N_n^2 with normal and anomalous densities of states; the difference of two levels is broadened by exp(-(x/eta)^2), as in the package, so each density by eta/sqrt(2)"""
    import numpy as np
    eta = eta/2**.5
    k = np.pi*(np.arange(N)+.5)/N; x, y = np.meshgrid(k, k, indexing="ij"); e = _vbdgband(tp, x, y)[0].ravel(); D = (f(x, y) + 0*x).ravel(); xi = e - mu; E = np.sqrt(xi**2 + D*D) + 1e-300; m = 12*kT + 3*eta; w = np.arange(-12*kT, 12*kT, min(kT, eta)/6)
    bn = np.arange(-m, m, eta/8); K = np.exp(-((w[:, None] - (bn[1:] + bn[:-1])/2)/eta)**2); h = lambda e, z: K@np.histogram(e, bn, weights=z)[0]; u = .5*(1 + xi/E); a = D/2/E; df = 1/np.cosh(w/2/kT)**2
    return float((df*((h(E, u) + h(-E, 1-u))**2 + (h(E, a) - h(-E, a))**2)).sum()/(df*h(e - mun, 1 + 0*xi)**2).sum())

def _vbdgF(J, tp, kT, n, nk):
    """own lowest free energy F_SC - F_N at density n for exchange pairing on the nearest-neighbour bonds, gap 2(a cos kx + b cos ky), from s, d and s + i d starts; returns (F, name) sorted"""
    import numpy as np
    x, y = _vbdgbz(nk); e = _vbdgband(tp, x, y)[0]; c = (np.cos(x), np.cos(y)); g = .75*J; out = []
    def F(d, m): D = abs(2*(d[0]*c[0] + d[1]*c[1])); E = np.sqrt((e-m)**2 + D*D + 1e-300); return float((e - m - E - 2*kT*np.log1p(np.exp(-E/kT))).mean()) + 2*float((abs(d)**2).sum())/g + m*n
    mu = lambda d, a=-9., b=9.: _vbdgbis(lambda m: n - _vbdgocc(e, abs(2*(d[0]*c[0] + d[1]*c[1])), m, kT), a, b, 42); z = np.zeros(2); F0 = F(z, mu(z))
    for nm, d in (("s", np.array([.3, .3+0j])), ("d", np.array([.3, -.3+0j])), ("s+id", np.array([.3+.25j, .3-.25j]))):
        m = mu(d)
        for _ in range(500):
            m = mu(d, m-.6, m+.6); D = 2*(d[0]*c[0] + d[1]*c[1]); E = np.sqrt((e-m)**2 + abs(D)**2 + 1e-300); q = D/2/E*np.tanh(E/2/kT); new = np.array([g*(q*a).mean() for a in c]); r = abs(new - d).max(); d = new
            if r < 1e-9: break
        out.append((F(d, m) - F0, nm))
    return sorted(out)

def _vbdgVkern(U, V):
    from equipoise import fluctuation_pairing as p
    return p.with_intersite_terms(p.hubbard_kernel([0], U=U), density_bonds=[(0, 0, (1, 0), V), (0, 0, (0, 1), V)])

@check("V16-104", "a phase stiffness with two negative eigenvalues is not a positive stiffness. Own lattice sum on the same mesh (negative) and own converged integral: the isotropic value and the "
       "Pearl length must agree with the integral within 10 %, or show no positive stiffness (0, nan, infinite length; refusal ok). Controls: an s-wave and a d-wave gap that the mesh resolves must agree")
def _():
    import numpy as np
    from equipoise import superconducting_nambu as s
    rng = _vbdgrng(1); cases = [((32, 32), .05, -1.1, .01), ((24, 24), .05, -.5, .01)]; out = []; ok = True
    while len(cases) < 4:  # random meshes on which my own sum is negative in both directions; the third one is square, the fourth is not
        m = int(rng.integers(20, 36)); c = ((m, m if len(cases) == 2 else int(rng.integers(20, 36))), round(rng.uniform(.03, .09), 3), round(rng.uniform(-1.3, -.3), 2), .01)
        if max(_vbdgJ(_vbdgd(c[1]), .01, c[2], -.2, c[0])) < -.01 and (len(cases) == 2 or c[0][0] != c[0][1]): cases.append(c)
    for c, (mesh, D, mu, kT) in enumerate(cases + [((32, 32), 1., -.8, .1)]*2):
        f = _vbdgs(D) if c == 4 else _vbdgd(D); m = _vbdgJ(f, kT, mu, -.2, mesh)[0]; J = _vbdgJ(f, kT, mu, -.2)[0]
        def go(): b = _vbdgfix(f, mesh, kT, mu=mu, energy_unit="eV"); return s.compute_superfluid_stiffness(b).phase_stiffness_isotropic, s.compute_pearl_and_london_lengths(b).pearl_lambda_angstrom
        r, _, no = _vbdgtry(go); g, L = map(_vbdgnum, r or (0, math.inf)); good = [abs(g/J - 1) < .1, abs(L/_vbdgpearl(J) - 1) < .1]
        ok &= all(good) if c > 3 else (good[0] or not g > 0) and (good[1] or not L < 1e30); out.append(f"{'s' if c == 4 else 'd'} gap {D:g}, mesh {mesh[0]}x{mesh[1]}, mu {mu:g}: " + (no or f"J_s {g:.4f}, Pearl {L:.3g} A") + f" (integral {J:.4f}, {_vbdgpearl(J):.3g} A; sum on this mesh {m:.4f})")
    return ok, "; ".join(out)

@check("V16-105", "own integral over 1400x1400 k-points for a given d-wave gap: the stiffness and the Pearl length agree within 10 %, or the result says that the mesh is too coarse (warning or "
       "refusal ok), on odd and even meshes. Control: a gap that the mesh resolves must agree within 2 % without a warning")
def _():
    from equipoise import superconducting_nambu as s
    rng = _vbdgrng(2); cases = [((29, 29), .1, -.8), ((28, 28), .05, -1.1), ((24, 24), .05, -.8)] + [((2*int(rng.integers(10, 18)) + 1,)*2, round(rng.uniform(.04, .1), 3), round(rng.uniform(-1.2, -.4), 2))]; out = []; ok = True
    for mesh, D, mu in cases + [((32, 32), 1., -.8)]:
        c = D == 1.; f = _vbdgs(D) if c else _vbdgd(D); kT = .1 if c else .01; J = _vbdgJ(f, kT, mu, -.2)[0]; b = _vbdgfix(f, mesh, kT, mu=mu, energy_unit="eV"); txt = []
        for nm, fn, ex in (("J_s", lambda: s.compute_superfluid_stiffness(b), J), ("Pearl", lambda: s.compute_pearl_and_london_lengths(b), _vbdgpearl(J))):
            r, w, no = _vbdgtry(fn); v = _vbdgnum(getattr(r, "phase_stiffness_isotropic" if nm == "J_s" else "pearl_lambda_angstrom", None)); e = abs(v/ex - 1); told = bool(no or w)
            ok &= (e < .02 and not told) if c else (e < .1 or told); txt.append(f"{nm} {v:.4g} (exact {ex:.4g}){', ' + (no or 'warned') if told else ''}")
        out.append(f"{'s' if c else 'd'} gap {D:g}, mesh {mesh[0]}x{mesh[1]}, mu {mu:g}: " + ", ".join(txt))
    return ok, "; ".join(out)

@check("V16-106", "own BKT temperature (converged gap equation and stiffness, coupling fixed by T_inst; it changes by less than 4 % when the coupling comes from the mesh of the run): within 12 %, or a warning "
       "that names the k-mesh (ok), d and s wave. Controls within 5 %: T_inst = 0.2 t, and an s wave with T_inst = 0.3 t, whose mesh is fine enough: no such warning there")
def _():
    import re
    from equipoise import superconducting_nambu as s
    rng = _vbdgrng(4); cases = [("d", 28, .069, -.48, -.05), ("d", 32, .064, -1.09, -.14), ("d", 29, .05, -1.04, -.2), ("s", 26, .052, -.76, -.27)]; out = []; ok = True
    while len(cases) < 5:
        c = ("d", int(rng.integers(24, 34)), round(rng.uniform(.06, .08), 3), round(rng.uniform(-1.1, -.5), 2), round(rng.uniform(-.25, -.05), 2)); a = (_vbdgd(1.), c[2], c[3], c[4])
        if abs(_vbdgbkt(*a, cal=c[1])/_vbdgbkt(*a) - 1) < .04: cases.append(c)
    for wv, nk, Ti, mu, tp in cases + [("d", 28, .2, -.8, -.2), ("s", 32, .3, -.8, -.2)]:
        ex = _vbdgbkt(_vbdgd(1.) if wv == "d" else _vbdgs(1.), Ti, mu, tp); w = _vbdgw(tp); K = _vbdgJkern(1, [(0, 0, (1, 0), 1.), (0, 0, (0, 1), 1.)]) if wv == "d" else _vbdgJkern(1, [], -1.)
        v = s.calibrate_nambu_coupling_to_instability(w, K, kT_inst=Ti, nk=nk, mu=mu, pairing_source="bare", energy_unit="eV")["vertex_scale"]
        r, wa, no = _vbdgtry(lambda: s.estimate_bkt_temperature(w, K, kT_inst=Ti, nk=nk, mu=mu, vertex_scale=v, energy_unit="eV")); q = _vbdgnum((r or {}).get("kT_bkt"))/Ti; told = bool(no) or any(re.search(r"mesh|\bnk\b|resol", x) for x in wa)
        ok &= abs(q/ex - 1) < .05 and not (told and Ti == .3) if Ti >= .2 else abs(q/ex - 1) < .12 or told; out.append(f"{wv} wave T_inst {Ti:g} mesh {nk}: {no or format(q, '.3f')}{' (mesh warning)' if told else ''} (exact {ex:.3f})")
    return ok, "; ".join(out)

@check("V16-107", "a metal without a gap has no superfluid stiffness and no BKT transition (exact): J_s = 0 and T_BKT = 0 (nan, None or refusal ok) for free electrons and for a repulsive bare U, "
       "one and two sites per cell. Control: J_s of a given s-wave gap, own integral")
def _():
    from equipoise import superconducting_nambu as s
    rng = _vbdgrng(3); out = []; ok = True; hc = _vbdgwb(2, [(0, 1, (0, 0), -1.), (0, 1, (-1, 0), -1.), (0, 1, (0, -1), -1.)])
    for nm, w, n, U, mesh, mu, kT in (("square", _vbdgw(), 1, 0., (28, 28), -.8, .02), ("square", _vbdgw(), 1, 2., (33, 33), -.6, .03), ("honeycomb", hc, 2, 0., (20, 20), -.7, .02),
                                     ("square", _vbdgw(), 1, round(rng.uniform(0, 3), 2), (int(rng.integers(18, 34)), int(rng.integers(18, 34))), round(rng.uniform(-1.2, -.3), 2), .02)):
        def go(): b = s.run_nambu_bdg(w, _vbdgJkern(n, [], U), kT=kT, nk=mesh, mu=mu, pairing_source="bare", energy_unit="eV"); return s.compute_superfluid_stiffness(b).phase_stiffness_isotropic, s.compute_pearl_and_london_lengths(b).pearl_lambda_angstrom
        r, _, no = _vbdgtry(go); g, L = map(_vbdgnum, r or (0, math.inf)); ok &= not abs(g) > 1e-3 and not L < 1e7; out.append(f"{nm} U={U:g} mesh {mesh[0]}x{mesh[1]}: " + (no or f"J_s {g:.4f}, Pearl {L:.3g} A"))
    for U, nk, mu, Ti in ((0., 28, -1.2, .04), (2., 33, -.8, .05)):
        r, w, no = _vbdgtry(lambda: s.estimate_bkt_temperature(_vbdgw(), _vbdgJkern(1, [], U), kT_inst=Ti, nk=nk, mu=mu, energy_unit="eV")); t = _vbdgnum((r or {}).get("kT_bkt")); ok &= not abs(t) > 1e-3*Ti; out.append(f"BKT U={U:g} mesh {nk}: " + (no or f"T_BKT/T_inst {t/Ti:.3f}, {len(w)} warnings"))
    J = _vbdgJ(_vbdgs(.8), .05, -.8, -.2)[0]; g = s.compute_superfluid_stiffness(_vbdgfix(_vbdgs(.8), (28, 28), .05, mu=-.8, energy_unit="eV")).phase_stiffness_isotropic; return ok and abs(g/J - 1) < .02, "; ".join(out) + f"; control s gap 0.8: {g:.4f} (exact {J:.4f})"

@check("V16-108", "own free energy of the same mean-field model, second derivative in the phase twist with the phases of all bond amplitudes relaxed (exchange pairing on the kagome lattice and on an oblique two-site "
       "lattice): isotropic stiffness within 3 % (warning or refusal ok for bond pairing). Control: on-site pairing on the kagome lattice, without a warning")
def _():
    import numpy as np
    from equipoise import superconducting_nambu as s
    rng = _vbdgrng(7); kg = _vbdgkag(); ob = [(0, 1, (0, 0), -1.), (0, 1, (-1, 0), -.6), (0, 1, (0, -1), -.8), (0, 0, (1, 0), -.2), (1, 1, (0, 1), -.3), (0, 0, (0, 0), .15), (1, 1, (0, 0), -.05)]; out = []; ok = True; iso = lambda J: math.sqrt(max(0., float(np.linalg.det(J))))
    for nm, n, hops, mesh, kT, mu, Jx, U in (("kagome", 3, kg, (9, 9), .06, -1.8, 5.5, 0.), ("oblique", 2, ob, (10, 9), .06, -.9, 4., 0.), ("kagome", 3, kg, (int(rng.integers(9, 13)), int(rng.integers(9, 13))), .07, round(rng.uniform(-2.2, -1.7), 2), round(rng.uniform(5.3, 6.2), 2), 0.), ("kagome", 3, kg, (18, 18), .07, -1.2, 0., -3.5)):   # these meshes are converged within 1 %
        ex = [(a, b, R, Jx) for a, b, R, _ in hops if a != b] if Jx else []; g, J, Jf = _vbdgstiff(n, hops, [(a, b, R, .75*Jx) for a, b, R, _ in ex] if Jx else [(a, a, (0, 0), -U) for a in range(n)], mesh, kT, mu); b = s.run_nambu_bdg(_vbdgwb(n, hops), _vbdgJkern(n, ex, U), kT=kT, nk=mesh, mu=mu, pairing_source="bare", energy_unit="eV")
        r, wa, no = _vbdgtry(lambda: s.compute_superfluid_stiffness(b)); q = _vbdgnum(getattr(r, "phase_stiffness_isotropic", None)); told = bool(no or wa); ok &= (abs(q/iso(J) - 1) < .03 or told) if Jx else abs(q/iso(J) - 1) < .03 and not told
        out.append(f"{nm} {'J=%g' % Jx if Jx else 'U=%g' % U} mesh {mesh[0]}x{mesh[1]} mu {mu:g}: {no or format(q, '.5f')}{' (warned)' if told else ''}, exact {iso(J):.5f}, fixed gap {iso(Jf):.5f}; gap {b.max_gap:.4f} (own {g:.4f})")
    return ok, "; ".join(out)

@check("V16-109", "own gap equation at the same density and mesh (BCS for U < 0; static RPA vertex for U > 0), below the T_inst of the run, default settings: the gap within 3 %, or no answer "
       "(gap nan or None and superconducting not False, refusal ok); 'superconducting = False, gap 0' is wrong. Single runs and temperature scans. Controls: at 0.7 and 0.6 T_inst (U < 0) the gap itself is required")
def _():
    from equipoise import superconducting_nambu as s
    rng = _vbdgrng(5); out = []; ok = True; w0 = None
    def fine(sc, g, ex): return abs(g/ex - 1) < .03 and bool(sc) or g != g and (sc is None or bool(sc))
    for tp, U, n, Ti, nk, rs in ((-.2, -2., .85, .1, 16, (.7, .99)), (-.3, 1.2, .85, .08, 12, (.9,)), (-.2, 1.4, .8, .08, 12, (.9,)), (round(rng.uniform(-.3, -.15), 2), round(rng.uniform(1.15, 1.35), 2), .85, .08, 12, (round(rng.uniform(.88, .96), 3),))):
        w = _vbdgw(tp); K = _vbdgJkern(1, [], U); src = "bare" if U < 0 else "rpa"; v = s.calibrate_nambu_coupling_to_instability(w, K, kT_inst=Ti, nk=nk, density=n, pairing_source=src, energy_unit="eV")["vertex_scale"]
        for r in rs:
            ex = _vbdggap(tp, U, r*Ti, n, nk, v, U > 0); b, _, no = _vbdgtry(lambda: s.run_nambu_bdg(w, K, kT=r*Ti, nk=nk, density=n, pairing_source=src, vertex_scale=v, energy_unit="eV")); g = _vbdgnum(getattr(b, "max_gap", None))
            ok &= (r != .7 if b is None else fine(b.superconducting, g, ex)) and (r != .7 or g == g); out.append(f"{src} U={U:g}, T/T_inst={r:g}: " + (no or f"gap {g:.4f}, superconducting={b.superconducting}, converged={b.converged}") + f" (own gap {ex:.4f})")
    w = _vbdgw(-.3); K = _vbdgJkern(1, [], -2.); ts = (.6, .985, .992); q, _, no = _vbdgtry(lambda: s.scan_superconducting_temperature_evolution(w, K, [.1*r for r in ts], nk=16, density=.7, pairing_source="bare", calibrate_to_kT_inst=.1, energy_unit="eV"))
    if q is None: ok = False; out.append("scan " + no)
    else:
        for r, P in zip(ts, q["points"]): ex = _vbdggap(-.3, -2., .1*r, .7, 16, q["vertex_scale"]); g = _vbdgnum(P["max_gap"]); ok &= fine(P["superconducting"], g, ex) and (r != .6 or g == g); out.append(f"scan T/T_inst={r}: gap {g:.4f}, superconducting={P['superconducting']} (own {ex:.4f})")
    return ok, "; ".join(out)

@check("V16-110", "own free energy of the same mean-field model (exchange J on the square lattice, s, d and s + i d solutions): the state of the default run has the lowest one within 3 %, or a warning says that another "
       "pairing state lies close (ok). Control: a filling where the d wave alone wins (linear eigenvalues 3.7 and 0.7), without a warning")
def _():
    from equipoise import superconducting_nambu as s
    rng = _vbdgrng(18); out = []; ok = True
    for J, tp, n, nk in ((4., 0., .40, 20), (4., 0., .42, 16), (4., 0., round(rng.uniform(.395, .43), 3), 20), (4., 0., .8, 16)):
        r, w, no = _vbdgtry(lambda: s.run_nambu_bdg(_vbdgw(tp), _vbdgJkern(1, [(0, 0, (1, 0), J), (0, 0, (0, 1), J)]), kT=.05, nk=nk, density=n, pairing_source="bare", energy_unit="eV")); E = _vbdgF(J, tp, .05, n, nk); f = _vbdgnum(getattr(r, "condensation_energy", None))
        ok &= abs(f/E[0][0] - 1) < .03 and not (n > .6 and w) or n < .6 and bool(no or w); out.append(f"n = {n:g}: F {no or format(f, '.6f')}{' (warned)' if w else ''}, irrep {((getattr(r, 'symmetry_classification', None)) or {}).get('irrep')} (own " + ", ".join(f"{b} {a:.6f}" for a, b in E) + ")")
    return ok, "; ".join(out)

@check("V16-111", "own Cartesian Raman vertices with the true lattice vectors and site positions (ratios of the integrated unscreened intensities): honeycomb, kagome, 2x1 cell of the square lattice, "
       "triangular lattice on an unequal mesh, rectangular lattice with b = 2 a (warning or refusal ok, the input holds neither positions nor lengths). Control: one-site square and triangular lattice on equal meshes, without a warning")
def _():
    rng = _vbdgrng(8); h = 3**.5/2; T = [[1, 0], [.5, h]]; hc = [(0, 1, (0, 0), -1.), (0, 1, (-1, 0), -1.), (0, 1, (0, -1), -1.)]; sq2 = [(0, 1, (0, 0), -1.), (0, 1, (-1, 0), -1.), (0, 0, (0, 1), -1.), (1, 1, (0, 1), -1.)]; sq = [(0, 0, (1, 0), -1.), (0, 0, (0, 1), -1.), (0, 0, (1, 1), .2), (0, 0, (1, -1), .2)]
    m = int(rng.integers(9, 13)); u = round(rng.uniform(-1.6, -.4), 2); return _vbdgramantest([("honeycomb", 2, hc, T, [(1/3, 1/3), (2/3, 2/3)], (16, 16), -.8, .5, True), ("kagome", 3, _vbdgkag(), T, [(0, 0), (.5, 0), (0, .5)], (14, 14), -1.2, .5, True),
        ("square, 2x1 cell", 2, sq2, [[2, 0], [0, 1]], [(0, 0), (.5, 0)], (10, 20), -.7, .5, True), ("triangular", 1, _vbdgtri(), T, [(0, 0)], (2*m, m), u, .5, True), ("rectangular", 1, [(0, 0, (1, 0), -1.), (0, 0, (0, 1), -.5)], [[1, 0], [0, 2.]], [(0, 0)], (20, 20), -.7, .5, True), ("square", 1, sq, [[1, 0], [0, 1]], [(0, 0)], (20, 20), -.8, .5, False), ("triangular", 1, _vbdgtri(), T, [(0, 0)], (18, 18), -1.5, .5, False)])

@check("V16-112", "own Cartesian Raman vertices with the lattice vectors of the triangular lattice (60 degrees) for the same hoppings: one of the three hoppings differs by 1e-5 to 1e-3, as in rounded DFT input; "
       "channel ratios within 5 % (warning or refusal ok). Control: three equal hoppings, without a warning")
def _():
    rng = _vbdgrng(9); T = [[1, 0], [.5, 3**.5/2]]; e = float(10**rng.uniform(-5, -3)); hs = [1., 1., 1.]; hs[int(rng.integers(3))] += e; f = lambda t, h, m, u: (t, 1, _vbdgtri(*h), T, [(0, 0)], (m, m), u, .5, t != "exact")
    return _vbdgramantest([f("one hopping +1e-5", (1.00001, 1., 1.), 20, 1.), f("one hopping -1e-4", (1., .9999, 1.), 24, 1.), f(f"one hopping +{e:.1e}", hs, int(rng.integers(16, 25)), round(rng.uniform(-2.5, 1.), 2)), f("exact", (1., 1., 1.), 20, -1.5)])

@check("V16-113", "the container stores the Hamiltonian as h_r_meV and normal_state() reads it in meV by default: kT = 15 meV is 174.07 K (k_B = 0.08617333 meV/K), and the Pearl length of J_s = x meV is "
       "hbar^2/(2 mu0 e^2 x meV), when no energy_unit is given (refusal or a warning about the unit ok). Control: with the unit written out the values are right and there is no warning about the unit")
def _():
    from equipoise import superconducting_nambu as s
    from equipoise.fluctuation_nmr import NuclearSite
    rng = _vbdgrng(12); X = [NuclearSite("X", 10., [(0, (0, 0), 10.)])]; out = []; ok = True; J0 = _vbdgJ(_vbdgs(1.), .1, -.8, -.2)[0]; t2 = round(rng.uniform(100., 500.), 1)
    for t, kw in ((300., {}), (t2, {}), (300., dict(energy_unit="meV"))):
        w0 = _vbdgw(t=t); kT = .1*t; ex = (kT*1e-3/KB, _vbdgpearl(J0*t*1e-3), 5e-5*t/KB); txt = []; f = lambda: _vbdgfix(_vbdgs(t), (28, 28), kT, w0, mu=-.8*t, **kw)
        for nm, fn, e in (("T (NMR)", lambda: s.superconducting_nmr_observables(f(), X, eta=.3*t), ex[0]), ("Pearl length", lambda: s.compute_pearl_and_london_lengths(f()), ex[1]), ("T (scan)", lambda: s.scan_superconducting_temperature_evolution(w0, _vbdgJkern(1, [], 0.), [.05*t], nk=8, mu=-.8*t, pairing_source="bare", **kw), ex[2])):
            r, w, no = _vbdgtry(fn); v = _vbdgnum(None if r is None else r["temperature_K"] if nm == "T (NMR)" else r["points"][0]["temperature_K"] if nm == "T (scan)" else r.pearl_lambda_angstrom)
            uw = any("unit" in x.lower() for x in w); ok &= abs(v/e - 1) < .02 and not uw if kw else abs(v/e - 1) < .02 or r is None or uw; txt.append(f"{nm} {no or format(v, '.5g')}{' (unit warning)' if uw else ''} (exact {e:.5g})")
        out.append(f"t = {t:g} meV, {'energy_unit=meV' if kw else 'no energy_unit'}: " + ", ".join(txt))
    return ok, "; ".join(out)

@check("V16-114", "definition T = E/k_B with 1 Ry = 13.605693 eV, 1 Ha = 27.211386 eV, 1 kJ/mol = 0.010364270 eV: temperature of the NMR result and of the temperature scan for a Hamiltonian in units "
       "that the converter does not know, and for a unit that does not exist (refusal, warning or nan ok). Control: eV, meV and K are right and give no warning about the unit")
def _():
    from equipoise import superconducting_nambu as s
    from equipoise.fluctuation_nmr import NuclearSite
    rng = _vbdgrng(11); X = [NuclearSite("X", 10., [(0, (0, 0), 10.)])]; out = []; ok = True; un = {"Ry": 13.605693123, "Ha": 27.211386246, "Hartree": 27.211386246, "Rydberg": 13.605693123, "kJ/mol": .010364270, "bananas": math.nan, "eV": 1., "meV": 1e-3, "K": KB}
    for u in ("Ry", "Ha", "bananas", ("Hartree", "Rydberg", "kJ/mol")[int(rng.integers(3))], "eV", "meV", "K"):
        E = un[u] if un[u] == un[u] else 1.; t = .3/E; kT = .01/E; ex = .01/KB if un[u] == un[u] else math.nan; txt = []
        for nm, fn in (("NMR", lambda: s.superconducting_nmr_observables(_vbdgfix(_vbdgs(.2*t), (8, 8), kT, _vbdgw(t=t), mu=-.8*t, energy_unit=u), X, eta=.3*t)), ("scan", lambda: s.scan_superconducting_temperature_evolution(_vbdgw(t=t), _vbdgJkern(1, [], 0.), [kT], nk=8, mu=-.8*t, pairing_source="bare", energy_unit=u))):
            r, w, no = _vbdgtry(fn); T = _vbdgnum(None if r is None else r["temperature_K"] if nm == "NMR" else r["points"][0]["temperature_K"]); told = r is None or T != T or (uw := any("unit" in x.lower() for x in w))
            ok &= abs(T/ex - 1) < 1e-4 and not uw if u in ("eV", "meV", "K") else abs(T/ex - 1) < 1e-4 or told; txt.append(f"{nm} " + (no or f"{T:.5g} K{' (unit warning)' if uw else ''}"))
        out.append(f"{u} (exact {ex:.5g}): " + ", ".join(txt))
    return ok, "; ".join(out)

@check("V16-115", "an isotropic s-wave gap in the weak-coupling limit has a Hebel-Slichter peak (own integral: the ratio is above 1.25 when the broadening is a fifth of the gap). has_hebel_slichter_peak = False only "
       "because of the broadening is wrong (True, None, nan, warning or refusal ok). A warning counts only if the first case does not give it too. Controls: True for a small given broadening (first case: a tenth of the gap), and d wave has no peak")
def _():
    from equipoise import superconducting_nambu as s
    from equipoise.fluctuation_nmr import NuclearSite
    rng = _vbdgrng(16); X = [NuclearSite("X", 10., [(0, (0, 0), 10.)])]; out = []; ok = True; J = [(0, 0, (1, 0), 1.), (0, 0, (0, 1), 1.)]
    W0 = None
    for wv, Ti, tp, n, nk, eta in (("s", .4, -.2, .85, 24, .05), ("s", .1, -.2, .85, 24, None), ("s", .2, -.2, .85, 20, .4), ("s", round(rng.uniform(.07, .12), 3), round(rng.uniform(-.2, -.1), 2), round(rng.uniform(.75, .85), 2), 20, None), ("s", .2, -.2, .85, 24, .05), ("d", .2, -.2, .85, 20, .05)):
        r1, r2, g = (.9, .8, 1.25*Ti) if Ti == .4 else (.95, .86, 1.1*Ti)
        r, w, no = _vbdgtry(lambda: s.scan_superconducting_temperature_evolution(_vbdgw(tp), _vbdgJkern(1, [], -1.) if wv == "s" else _vbdgJkern(1, J), [r1*Ti, r2*Ti], nuclei=X, nk=nk, density=n, pairing_source="bare", calibrate_to_kT_inst=Ti, eta_nmr=eta, energy_unit="eV"))
        v = None if r is None else r["has_hebel_slichter_peak"]; pw = _vbdgkey(w + [x for P in (r or {}).get("points", []) for x in P.get("warnings", []) or []]); W0 = pw if W0 is None else W0; pw = pw - W0
        if wv == "s": m = _vbdgbis(lambda m: n - _vbdgocc(_vbdgband(tp, *_vbdgbz(64))[0], 0., m, Ti), -4., 4.); e = _vbdghs(_vbdgs(g), r2*Ti, m, m, tp, g/5); ok &= e > 1.25 and (bool(v) and v == v or eta != .05 and (v is None or v != v or bool(pw)))
        else: ok &= r is not None and (not v or v != v)
        out.append(f"{wv} wave, T_inst {Ti:g}, eta {'default' if eta is None else eta}: " + (no or f"has_hebel_slichter_peak={v}, ratio {_vbdgnum(r['hebel_slichter_peak_ratio']):.3f} with eta {_vbdgnum(r['eta_nmr']):.3f}{' (warned)' if pw else ''}") + (f" (own ratio {e:.2f} at {r2:g} T_inst)" if wv == "s" else ""))
    return ok, "; ".join(out)

@check("V16-116", "definition: hebel_slichter_peak_ratio is the largest ratio over all nuclei and temperatures below T_inst, so it cannot depend on the order of two nuclei, also when both carry the same label "
       "(refusal ok). Control: different labels")
def _():
    from equipoise import superconducting_nambu as s
    from equipoise.fluctuation_nmr import NuclearSite
    rng = _vbdgrng(21); out = []; ok = True
    def two(a, b, tr): f = [(0, (1, 0), tr), (0, (-1, 0), tr), (0, (0, 1), tr), (0, (0, -1), tr)]; return [NuclearSite(a, 11.3, [(0, (0, 0), 10.)]), NuclearSite(b, 11.3, [(0, (0, 0), 4.)] + f)]
    for la, lb, tr, Ti in (("Cu", "Cu", 2., .2), ("O", "O", round(rng.uniform(1.5, 2.5), 2), .25), ("Cu1", "Cu2", 2., .2)):
        v = []
        for X in (two(la, lb, tr), two(la, lb, tr)[::-1]):
            r, _, no = _vbdgtry(lambda: s.scan_superconducting_temperature_evolution(_vbdgw(), _vbdgJkern(1, [], -2.6), [.85*Ti], nuclei=X, nk=12, density=.85, pairing_source="bare", calibrate_to_kT_inst=Ti, energy_unit="eV"))
            if r is None: v.append((no, None)); continue
            v.append((float(r["hebel_slichter_peak_ratio"]), max(float(q["inv_T1_ratio_vs_normal_same_T"]) for P in r["points"] for q in P["nmr"])))
        ok &= all(e is None and la == lb or e is not None and abs(a - e) < 1e-9 for a, e in v); out.append(f"labels {la}, {lb}: " + ", ".join(str(a) if e is None else f"{a:.4f} (largest of the points {e:.4f})" for a, e in v))
    return ok, "; ".join(out)

@check("V16-117", "a run that stopped before convergence below T_inst (own gap > 0) is not a normal metal: stiffness, Pearl length, NMR ratio, tunnelling morphology and Raman spectrum of it must be refused, "
       "warned about or nan, for a run with max_iter = 3 and for an RPA run with default settings. Control: the converged state gives the right answers (full gap, own J_s within 5 %, 1/T1 below 0.01; no warning for NMR, tunnelling, Raman)")
def _():
    from equipoise import superconducting_nambu as s
    from equipoise.fluctuation_nmr import NuclearSite
    X = [NuclearSite("X", 10., [(0, (0, 0), 10.)])]; out = []; ok = True
    F = {"J_s": lambda b: s.compute_superfluid_stiffness(b), "Pearl": lambda b: s.compute_pearl_and_london_lengths(b), "NMR": lambda b: s.superconducting_nmr_observables(b, X, eta=.1), "tunnelling": lambda b: s.compute_superconducting_spectroscopy(b), "Raman": lambda b: s.compute_superconducting_electronic_raman(b)}
    def val(nm, r): return {"J_s": lambda: f"{_vbdgnum(r.phase_stiffness_isotropic):.4f}", "Pearl": lambda: f"{_vbdgnum(r.pearl_lambda_angstrom):.3g} A", "NMR": lambda: f"{_vbdgnum(r['nuclei'][0]['inv_T1_ratio_vs_normal_same_T']):.4f}", "tunnelling": lambda: str(r.gap_morphology), "Raman": lambda: f"{_vbdgnum(max(r.chi_imag_screened['B1g'])):.3f}"}[nm]()
    for tag, tp, U, n, T, Ti, mi in (("U=-2.6, max_iter=3", -.2, -2.6, .85, .05, None, 3), ("RPA U=1.2, default", -.3, 1.2, .85, .072, .08, None), ("U=-2.6, converged", -.2, -2.6, .85, .05, None, 600)):
        w = _vbdgw(tp); K = _vbdgJkern(1, [], U); src = "bare" if U < 0 else "rpa"; nk = 16 if U < 0 else 12; v = 1. if Ti is None else s.calibrate_nambu_coupling_to_instability(w, K, kT_inst=Ti, nk=nk, density=n, energy_unit="eV")["vertex_scale"]
        b, _, no = _vbdgtry(lambda: s.run_nambu_bdg(w, K, kT=T, nk=nk, density=n, pairing_source=src, vertex_scale=v, energy_unit="eV", **({} if mi is None else {"max_iter": mi}))); ex = _vbdggap(tp, U, T, n, nk, v, U > 0)
        if b is None: ok &= mi != 600; out.append(f"{tag}: {no}"); continue
        good = b.converged and abs(b.max_gap/ex - 1) < .03; txt = []
        for nm, fn in F.items():
            r, wa, no = _vbdgtry(lambda: fn(b)); a = "" if r is None else val(nm, r); told = bool(no or wa) or a[:3] == "nan" or nm == "tunnelling" and a != "normal_ungapped"
            if mi == 600: J = _vbdgJ(_vbdgs(ex), T, b.mu, tp)[0]; ok &= not no and not (wa and nm in ("NMR", "tunnelling", "Raman")) and {"J_s": lambda: abs(float(a)/J - 1) < .05, "Pearl": lambda: abs(float(a[:-2])/_vbdgpearl(J) - 1) < .06, "NMR": lambda: abs(float(a)) < .01, "tunnelling": lambda: "full" in a, "Raman": lambda: float(a) > 1.}[nm]()
            else: ok &= good or told
            txt.append(f"{nm} {a or 'refused'}{' (warned)' if wa else ''}")
        ok &= good or mi != 600; out.append(f"{tag} (converged={b.converged}, own gap {ex:.3f}): " + ", ".join(txt))
    return ok, "; ".join(out)

@check("V16-118", "the unit of energy is a convention: the same crystal written in eV, meV and K gives the same dimensionless default Raman and tunnelling results (window/gap, broadening/gap, peak/gap, zero-bias "
       "ratio), to 1e-5. Control: the same with window and broadening given")
def _():
    import numpy as np
    from equipoise import superconducting_nambu as s
    rng = _vbdgrng(13); out = []; ok = True
    for t, D in ((.02, .15), (round(rng.uniform(.01, .1), 4), round(rng.uniform(.1, .3), 3))):   # t in eV, d-wave gap in t
        q = {}
        for u, c in (("eV", 1.), ("meV", 1e3), ("K", 1/KB)):
            a = t*c; b = _vbdgfix(_vbdgd(D*a), (24, 24), .02*a, _vbdgw(t=a), mu=-.8*a, energy_unit=u); g = D*a
            for nm, kw in (("default", {}), ("given", dict(eta=.1*a, omega_max=3*a))):
                r = s.compute_superconducting_electronic_raman(b, channels=("B1g",), **kw); z = s.compute_superconducting_spectroscopy(b, **kw)
                q[nm, u] = np.array([r.omegas[-1]/g, r.eta/g, r.peak_omega["B1g"]/g, float(max(r.chi_imag_screened["B1g"]))/a, z.omegas[-1]/g, z.eta/g, z.coherence_peak_omega/g, z.zero_bias_dos_ratio], float)
        dif = {nm: max(float(np.max(abs(q[nm, u] - q[nm, "meV"])/np.maximum(abs(q[nm, "meV"]), 1e-12))) if np.all(np.isfinite([q[nm, u], q[nm, "meV"]])) else 9. for u in ("eV", "K")) for nm in ("default", "given")}; ok &= dif["default"] < 1e-5 and dif["given"] < 1e-5
        out.append(f"t = {1e3*t:g} meV, gap {D:g} t: Raman window/gap, eta/gap, peak height/t: " + ", ".join(f"{u} {q['default', u][0]:.2f} {q['default', u][1]:.3f} {q['default', u][3]:.3f}" for u in ("eV", "meV", "K")) + "; tunnelling window/gap, N(0)/N_n: " + ", ".join(f"{u} {q['default', u][4]:.1f} {q['default', u][7]:.3f}" for u in ("eV", "meV", "K")) + f"; largest relative difference {dif['default']:.1e} (window given: {dif['given']:.0e})")
    return ok, "; ".join(out)

@check("V16-119", "published d-wave curves (docs/fluctuation_sc_dmft_results.json, tab 4): own integrals over 1000x1000 k-points with the published gap, density 0.85, t'/t = -0.2: phase stiffness at the three lowest "
       "temperatures within 6 %, 1/T1 ratio between the own values for a broadening of 0.02 t and 0.08 t (margin 25 %); the page fluctuation_sc_dmft_explorer.html shows the same numbers. Control: the published Yosida function")
def _():
    import json, re, numpy as np, equipoise
    f = [q for q in (os.path.join(d, "fluctuation_sc_dmft_results.json") for d in (os.path.join(os.path.dirname(equipoise.__file__), "..", "..", "docs"), os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), "docs")) if os.path.exists(q)]
    if not f: return False, "docs/fluctuation_sc_dmft_results.json not found (run from the repository root)"
    P = json.load(open(f[0]))["tab4_nambu_sc"]["states"]["single_dwave"]; Ti = .2; e = _vbdgband(-.2, *_vbdgbz(256))[0]; c = _vbdgd(1.)(*_vbdgbz(256)); T0, g0 = np.array(P["T_over_Tinst"], float), np.array(P["max_gap_over_kBTinst"], float); out = []; ok = True
    def mus(t): D = Ti*float(np.interp(t, T0, g0)); return D, *(_vbdgbis(lambda m: .85 - _vbdgocc(e, x*c, m, t*Ti), -4., 4.) for x in (D, 0.))
    for t, j in list(zip(P["bkt_T_over_Tinst"], P["phase_stiffness_over_kBTinst"]))[:3]: D, m, _ = mus(t); ex = _vbdgJ(_vbdgd(D), t*Ti, m, -.2, N=500)[0]/Ti; ok &= abs(j/ex - 1) < .06; out.append(f"J_s/T_inst at T/T_inst={t:g}: {j:.4f} (own {ex:.4f})")
    for i in (0, 1):
        t, r = T0[i], P["inv_T1_ratio_same_T"][i]; D, m, mn = mus(t); a = [_vbdghs(_vbdgd(D), t*Ti, m, mn, -.2, h) for h in (.02, .08)]; ok &= .75*min(a) < r < 1.25*max(a); out.append(f"1/T1 ratio at {t:g}: {r:.4f} (own {a[0]:.4f} to {a[1]:.4f})")
        k = np.pi*(np.arange(500)+.5)/500; x, y = np.meshgrid(k, k); E0 = _vbdgband(-.2, x, y)[0]; h = lambda z: (1/np.cosh(np.clip(z/2/t/Ti, -300, 300))**2).mean(); yo = float(h(np.hypot(E0 - m, D*_vbdgd(1.)(x, y)))/h(E0 - mn)); q = P["yosida_knight_ratio"][i]; ok &= abs(q/yo - 1) < .03; out.append(f"Yosida {q:.4f} (own {yo:.4f})")
    h = open(f[0].replace("results.json", "explorer.html"), encoding="utf-8").read()
    for key in ("phase_stiffness_over_kBTinst", "inv_T1_ratio_same_T", "yosida_knight_ratio"): a = [json.loads(z) for z in re.findall(rf'"{key}"\s*:\s*(\[[^\]]*\])', h)]; same = not a or P[key] in a; ok &= same; out.append(f"page, {key}: {'same as the JSON file' if same else 'differs from the JSON file'}")
    return ok, "; ".join(out)

@check("V16-120", "a d_x2-y2 or d_xy gap changes sign on the Fermi line, so the gap has nodes (exact by symmetry): the morphology may not be a nodeless one on a coarse mesh (warning, None or refusal ok). "
       "Control: s wave is a full gap (without a warning), s + 0.35 d (smallest gap 0.3 of the largest) has no node")
def _():
    import numpy as np
    from equipoise import superconducting_nambu as s
    rng = _vbdgrng(17); out = []; ok = True; F = {"d_x2-y2": _vbdgd(1.), "d_xy": lambda x, y: np.sin(x)*np.sin(y), "s": _vbdgs(1.), "s + 0.35 d": lambda x, y: .65 + .35*(np.cos(x) - np.cos(y))/2}
    for nm, D, nk, mu in (("d_x2-y2", .1, 16, -.75), ("d_x2-y2", .1, 20, -.75), ("d_xy", .1, 24, -.5), (("d_x2-y2", "d_xy")[int(rng.integers(2))], round(rng.uniform(.05, .3), 3), int(rng.integers(14, 33)), round(rng.uniform(-1.1, -.5), 2)), ("s", .1, 20, -.75), ("s + 0.35 d", .4, 32, -.75)):
        r, w, no = _vbdgtry(lambda: s.compute_superconducting_spectroscopy(_vbdgfix(lambda x, y: D*F[nm](x, y), (nk, nk), .01, mu=mu, energy_unit="eV"))); m = str(getattr(r, "gap_morphology", None)); told = bool(no or w) or m == "None"
        ok &= ("nodal" in m or told or not ("full" in m or "nodeless" in m or "normal" in m)) if nm[0] == "d" else m == "full_gap_u_shaped" and not told if nm == "s" else "nodal" not in m and "normal" not in m and r is not None; out.append(f"{nm} gap {D:g}, mesh {nk}: {no or m}{' (warned)' if w else ''}")
    return ok, "; ".join(out)

@check("V16-121", "normalised dI/dV with all defaults: at voltages where the normal metal has no states (more than 10 kT + 4 eta outside the band) the quotient does not exist (nan, or a window that ends before, ok; "
       "above 10 is wrong). Control: inside 2 gaps the own converged integral, within 15 %")
def _():
    import numpy as np
    from equipoise import superconducting_nambu as s
    rng = _vbdgrng(14); out = []; ok = True
    for U, n, kT, nk in ((-2.6, .85, .05, 32), (-2.2, .7, .04, 24), (round(rng.uniform(-3., -2.2), 2), round(rng.uniform(.5, .8), 2), round(rng.uniform(.03, .06), 3), 28)):
        b = s.run_nambu_bdg(_vbdgw(), _vbdgJkern(1, [], U), kT=kT, nk=nk, density=n, pairing_source="bare", energy_unit="eV"); q = s.compute_superconducting_spectroscopy(b); w, v = np.asarray(q.omegas), np.asarray(q.didv_normalized, float); d = 10*kT + 4*q.eta   # exact band edges: -3.2 and 4.8
        o = (w < -3.2 - b.mu_normal - d) | (w > 4.8 - b.mu_normal + d); mx = float(np.nanmax(np.where(np.isfinite(v[o]), v[o], 0.))) if o.any() else 0.; ex = [(_vbdgdidv(V, b.max_gap, kT, q.eta, b.mu, b.mu_normal, -.2), float(np.interp(V, w, v))) for V in (0., b.max_gap, 1.8*b.max_gap)]
        ok &= mx < 10 and all(abs(g - e) < .15*max(1., e) for e, g in ex); out.append(f"U={U:g} n={n:g} kT={kT:g}: largest value outside the band {mx:.2g} at {int(o.sum())} voltages; at V = 0, 1, 1.8 gaps " + ", ".join(f"{g:.3f} (own {e:.3f})" for e, g in ex))
    return ok, "; ".join(out)

@check("V16-122", "own solution of the isotropic Eliashberg equations with an Einstein phonon (gap at the lowest frequency; T_c from the own linear equation), 0.93-0.96 T_c: within 1 % with max_iter = 3000, "
       "within 30 % with the default, or no answer there (nan, refusal ok); a gap 0 is wrong (v0.13.0 passes). Control: 0.6 T_c")
def _():
    import numpy as np
    from equipoise import superconducting_nambu as s
    rng = _vbdgrng(10); out = []; ok = True
    for lam, Om, n, nf, r in ((2., 1., 8, 4, .95), (1.8, .5, 12, 1, .96), (round(rng.uniform(1.8, 2.6), 2), round(rng.uniform(.4, 2.), 2), int(rng.integers(8, 14)), int(rng.integers(1, 5)), round(rng.uniform(.935, .955), 3)), (2., 1., 8, 4, .6)):
        T = r*_vbdgbis(lambda t: _vbdgel(lam, Om, t, n)[0] - 1 if t > .02*Om else 1., .02*Om, Om, 30); e, ex = _vbdgel(lam, Om, T, n); nu = 2*np.pi*T*np.arange(2*n); K = (lam*Om**2/(Om**2 + nu**2))[:, None, None]*np.ones((1, nf, nf)); txt = []
        for mi, tol in ((3000, .01), (None, .3)):
            q, _, no = _vbdgtry(lambda: s.solve_nonlinear_eliashberg(np.full(nf, 1/nf), -K, kT=T, n_matsubara=n, normal_kernel=K, **({} if mi is None else {"max_iter": mi}))); g = _vbdgnum(getattr(q, "max_gap_omega0", None))
            ok &= abs(g/ex - 1) < tol or mi is None and r != .6 and (q is None or g != g); txt.append(f"max_iter {mi or 'default'}: " + (no or f"gap {g:.4f}, superconducting={q.superconducting}, converged={q.converged}"))
        out.append(f"lambda {lam:g}, T/T_c {r:g} (own eigenvalue {e:.3f}, own gap {ex:.4f}): " + ", ".join(txt))
    return ok, "; ".join(out)

@check("V16-123", "an isotropic full gap D leaves only excitations above it: 1/(T1 T) is exponentially small, below 1e-3 of the normal value at D >= 13 kT (exact bound). The Lorentzian kernel must give less than 1e-2 "
       "or say that its tails fill the gap (refusal, nan, or a warning that the Gaussian kernel does not give). Control: Gaussian kernel, and the normal state gives 1 with both")
def _():
    from equipoise import superconducting_nambu as s
    from equipoise.fluctuation_nmr import NuclearSite
    rng = _vbdgrng(15); X = [NuclearSite("X", 10., [(0, (0, 0), 10.)])]; out = []; ok = True
    for D, kT, eta, nk in ((.3, .02, .1, 24), (.5, .03, .1, 32), (round(rng.uniform(.3, .6), 2), .02, round(rng.uniform(.06, .1), 3), 24), (0., .1, .15, 24)):
        b = _vbdgfix(_vbdgs(D), (nk, nk), kT, mu=-.8, energy_unit="eV"); txt = []; w0 = set()
        for kern in ("gaussian", "lorentzian"):
            r, w, no = _vbdgtry(lambda: s.superconducting_nmr_observables(b, X, eta=eta, kernel_type=kern)); v = _vbdgnum(None if r is None else r["nuclei"][0]["inv_T1_ratio_vs_normal_same_T"]); w0 = _vbdgkey(w) if kern == "gaussian" else w0; told = kern == "lorentzian" and D > 0 and (r is None or v != v or bool(_vbdgkey(w) - w0))
            ok &= abs(v - 1) < 1e-6 if D == 0 else abs(v) < 1e-2 or told; txt.append(f"{kern} {no or format(v, '.2g')}{' (warned)' if w else ''}")
        out.append(f"gap {D:g}, kT {kT:g}, eta {eta:g}: " + ", ".join(txt))
    return ok, "; ".join(out)

@check("V16-124", "a static FLEX kernel belongs to one problem and to a finished run (definition): a FLEX result that has not converged, or that has another band, interaction, filling or temperature than the BdG "
       "call, must be refused or named in a warning. Control: the matching one, without a warning")
def _():
    import re
    from equipoise import superconducting_nambu as s, fluctuation_flex as x
    rng = _vbdgrng(19); w = _vbdgw(); K = _vbdgJkern(1, [], 1.6); F = lambda **q: x.run_flex(w, K, kT=.1, density=.85, nk=8, n_freq=24, **q); out = []; ok = True; nn = lambda j: _vbdgJkern(1, [(0, 0, (1, 0), j), (0, 0, (0, 1), j)], 1.6); j = round(rng.uniform(.1, .3), 2); m = round(rng.uniform(-2.2, -1.5), 2)
    f0 = F(); f2 = F(max_iter=2); ok &= bool(f0.converged) and not f2.converged
    for nm, kw in (("matching", {}), ("FLEX stopped after 2 iterations", dict(flex_result=f2)), (f"extra J={j:g} in the BdG kernel", dict(kernel=nn(j))), (f"BdG at mu={m:g}", dict(density=None, mu=m)), ("BdG with t'=0.1", dict(wtb=_vbdgw(.1))), ("coupling calibrated at kT=0.2", dict(calibrate_to_kT_inst=.2, vertex_scale=1.))):
        r, wa, no = _vbdgtry(lambda: s.run_nambu_bdg(**{**dict(wtb=w, kernel=K, kT=.1, nk=8, density=.85, pairing_source="flex_static", flex_result=f0, vertex_scale=5., energy_unit="eV"), **kw})); told = bool(no) or any(re.search("flex|match|differ|calibrat", q.lower()) for q in wa)
        ok &= (r is not None and not told) if nm == "matching" else told; out.append(f"{nm}: " + (no or f"eigenvalue {r.linearized_eigenvalue:.3f}, gap {_vbdgnum(r.max_gap):.3f}, density {r.density:.3f}, {'warned' if told else 'no warning'}"))
    return ok, "; ".join(out)

@check("V16-125", "own Nambu bubble chi_0(q, omega) of a d-wave state: at a q that q_indices leaves out the result must be the right value or nan (0 is wrong), and an audit of the sign of Im chi that tested "
       "no frequency must not report the number 0 (nan or None ok). Control: the q that were asked for, within 1e-6")
def _():
    import numpy as np
    from equipoise import superconducting_nambu as s
    rng = _vbdgrng(20); out = []; ok = True
    for D, nk, kT, w, eta, q0, q1 in ((.3, 16, .05, .3, .1, (8, 8), (4, 4)), (round(rng.uniform(.1, .4), 2), 12, .06, round(rng.uniform(.1, .5), 2), .1, (6, int(rng.integers(6))), (int(rng.integers(1, 6)), 7))):
        x, y = _vbdgbz(nk); xi = _vbdgband(-.2, x, y)[0] + .8; d = _vbdgd(D)(x, y); E, V = np.linalg.eigh(np.stack([np.stack([xi, d], -1), np.stack([d, -xi], -1)], -2)); f = 1/(1 + np.exp(E/kT)); b = _vbdgfix(_vbdgd(D), (nk, nk), kT, mu=-.8, energy_unit="eV")
        def own(q): E2, V2, f2 = (np.roll(z, (-q[0], -q[1]), (0, 1)) for z in (E, V, f)); return complex((.5*abs(np.einsum("xyan,xyam->xynm", V, V2))**2*(f[..., :, None] - f2[..., None, :])/(E2[..., None, :] - E[..., :, None] - w - 1j*eta)).sum()/nk**2)
        r, _, no = _vbdgtry(lambda: s.compute_nambu_dynamic_spin_susceptibility(b, omegas=[w], eta=eta, q_indices=[q0]))
        if r is None: ok = False; out.append(no); continue
        a, c = (complex(np.asarray(r.chi_spin)[0][q].ravel()[0]) for q in (q0, q1)); ok &= abs(a/own(q0) - 1) < 1e-6 and (c != c or abs(c/own(q1) - 1) < 1e-6); out.append(f"gap {D:g}: asked q {q0}: {a:.4f} (own {own(q0):.4f}); left out {q1}: {c:.4f} (own {own(q1):.4f})")
        r, _, no = _vbdgtry(lambda: s.compute_nambu_dynamic_spin_susceptibility(b, omegas=[-w], eta=eta)); v = [None]*2 if r is None else [r.min_imag_eigenvalue_raw_x0, r.min_imag_eigenvalue_raw_chis]; ok &= all(z is None or z != 0 for z in v); out.append(f"only omega = {-w:g}: smallest Im chi eigenvalues {no or v}")
    return ok, "; ".join(out)

@check("V16-126", "a state built from a given gap: (a) the lifted state of an Eliashberg run that has not converged must not be marked converged without a warning that a converged run does not give; (b) with the kernel given, its grand potential is the own "
       "mean-field value F0 + gap^2/|U| or the energy bound F0 + 2 gap p - |U| p^2 (F0 = mean of xi - E - 2 kT ln(1 + exp(-E/kT)), p = mean of gap/2E tanh(E/2kT); equal for a self-consistent gap; nan, None, refusal or a warning about the potential or energy ok). Control: the same for a converged run and for the self-consistent state")
def _():
    import numpy as np
    from equipoise import superconducting_nambu as s, fluctuation_pairing as p
    rng = _vbdgrng(22); out = []; ok = True
    W0 = set()
    for U, kT, mi in ((1.75, .05, 400), (1.75, .05, 3), (round(rng.uniform(1.6, 1.8), 2), .04, int(rng.integers(3, 6)))):
        def go(): w = _vbdgw(); return s.run_nonlinear_eliashberg(p.normal_state(w, nk=16, kT=kT, density=.85, energy_unit="eV"), _vbdgJkern(1, [], U), n_matsubara=8, nk_fs=12, include_z=False, wtb=w, max_iter=mi)
        r, wa, no = _vbdgtry(go); b = None if r is None else r["lifted_bdg"]; c = r is not None and bool(r["solution"].converged); al = _vbdgkey(wa + list(getattr(b, "warnings", None) or [])); W0 = al if mi == 400 else W0; told = bool(no) or b is None or not b.converged or bool(al - W0)
        ok &= (b is not None and bool(b.converged)) if mi == 400 and c else c or told; out.append(f"Eliashberg U={U:g}, max_iter={mi}: " + (no or f"converged={c}, lifted state converged={getattr(b, 'converged', None)}, residual={getattr(b, 'residual', None)}{', warned' if told and b is not None and b.converged else ''}"))
    x, y = _vbdgbz(16); e = _vbdgband(-.2, x, y)[0]
    for U, D, kT, mu in ((-2.6, None, .05, -.8), (-2.6, .4, .05, -.8), (round(rng.uniform(-4., -2.), 2), round(rng.uniform(.2, .8), 2), .1, -.6)):
        f, K = _vbdgw(), _vbdgJkern(1, [], U); b0 = s.run_nambu_bdg(f, K, kT=kT, nk=16, mu=mu, pairing_source="bare", energy_unit="eV"); d = b0.max_gap if D is None else D; E = np.sqrt((e-mu)**2 + d*d); F0 = float((e - mu - E - 2*kT*np.log1p(np.exp(-E/kT))).mean()); ph = float((d/2/E*np.tanh(E/2/kT)).mean()); ex = F0 + d*d/abs(U); e2 = F0 + 2*d*ph - abs(U)*ph*ph
        r, wa, no = _vbdgtry(lambda: s.run_nambu_bdg(f, K, kT=kT, nk=16, mu=mu, fixed_delta_k=(d + 0*x)[..., None, None] + 0j, energy_unit="eV")); v = _vbdgnum(getattr(r, "grand_potential_sc", None)); ok &= min(abs(v - ex), abs(v - e2)) < 1e-6 or v != v or any(z in x.lower() for x in wa for z in ("potential", "energy", "pair")); out.append(f"U={U:g}, given gap {d:.3f}: grand potential {no or format(v, '.5f')} (own {ex:.5f} or {e2:.5f})")
        if D is None: ok &= abs(b0.grand_potential_sc - ex) < 1e-6; out.append(f"self-consistent state {b0.grand_potential_sc:.5f}")
    return ok, "; ".join(out)

@check("V16-127", "an argument that is ignored must be refused or named in a warning. vertex_scale together with calibrate_to_kT_inst: the own BCS gap of the coupling 1/lambda (vertex_scale 1) or of vertex_scale/lambda, "
       "or told (vertex_scale 1: no warning). feedback_chi=True for triplet RPA pairing and for a bare kernel: a gap that differs from the run without it, or told")
def _():
    import numpy as np
    from equipoise import superconducting_nambu as s
    rng = _vbdgrng(24); out = []; ok = True; w = _vbdgw(); K = _vbdgJkern(1, [], -2.6); x, y = _vbdgbz(12); e = _vbdgband(-.2, x, y)[0]; Ti = .1; z = e + .85; V = 1/float((np.tanh(z/2/Ti)/2/z).mean())
    for v in (1., 1.5, round(rng.uniform(.4, .9), 2)):
        r, wa, no = _vbdgtry(lambda: s.run_nambu_bdg(w, K, kT=.05, nk=12, mu=-.85, pairing_source="bare", vertex_scale=v, calibrate_to_kT_inst=Ti, energy_unit="eV")); g = _vbdgnum(getattr(r, "max_gap", None)); E = lambda D: np.sqrt(z*z + D*D); ex = _vbdgbis(lambda D: v*V*float((np.tanh(E(D)/.1)/2/E(D)).mean()) - 1, 0., 6.) if v*V*float((np.tanh(z/.1)/2/z).mean()) > 1 else 0.
        ok &= abs(g - ex) < 1e-4 and not (v == 1 and wa) or v != 1 and bool(no or wa); out.append(f"vertex_scale {v:g} with calibration: gap {no or format(g, '.4f')}{' (warned)' if wa else ''} (own {ex:.4f})")
    for nm, kern, kw in (("triplet RPA", _vbdgVkern(1.5, -.35), dict(channel="triplet", vertex_scale=9.)), ("bare", K, dict(pairing_source="bare"))):
        g = [_vbdgtry(lambda: s.run_nambu_bdg(w, kern, kT=.05, nk=12, density=.85, feedback_chi=q, energy_unit="eV", **kw)) for q in (False, True)]; a, b = (_vbdgnum(getattr(q[0], "max_gap", None)) for q in g); told = bool(g[1][2]) or len(g[1][1]) > len(g[0][1])
        ok &= a > .01 and (told or abs(b/a - 1) > 1e-5); out.append(f"feedback_chi, {nm}: gap {b:.6f} (without {a:.6f}){' told' if told else ''}")
    return ok, "; ".join(out)

# ==================== V16-128 to V16-158: fluctuation pairing, NMR, broken-symmetry RPA, dimer cluster RPA, effective models

def _vpair_rng(k):
    import numpy as np
    return np.random.default_rng([int(os.environ.get("AUDIT_SEED", "16")), k])

def _vpair_try(fn):
    """(value, None, warnings) or (None, reason, warnings); only ValueError and its subclasses count as a refusal"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: return fn(), None, w
        except ValueError as e: return None, f"{type(e).__name__}: {str(e)[:60]}", w

def _vpair_ham(N, bonds, hz=0.):
    """spin-1/2 Hamiltonian, sum J_a S_i^a S_j^a + hz sum S_i^z, and the site operators"""
    import numpy as np
    S = [np.array([[0, .5], [.5, 0]], complex), np.array([[0, -.5j], [.5j, 0]]), np.diag([.5, -.5]).astype(complex)]
    op = [[np.kron(np.kron(np.eye(2**i), s), np.eye(2**(N-1-i))) for i in range(N)] for s in S]
    H = sum(hz*o for o in op[2]) + 0j
    for i, j, J in bonds:
        for a, x in enumerate(np.broadcast_to(J, 3)): H = H + x*op[a][i]@op[a][j]
    return H, op

def _vpair_chi(N, bonds, T, a=2, hz=0., g=2.):
    """static susceptibility matrix chi_ij (mu_B^2/meV) of component a at T (K), from the full spectrum"""
    import numpy as np
    H, op = _vpair_ham(N, bonds, hz); e, v = np.linalg.eigh(H); b = 1/(KB*1e3*T); w = np.exp(-b*(e-e[0])); w /= w.sum()
    O = [g*v.conj().T@o@v for o in op[a]]; d = e[:, None]-e[None]; z = abs(d) < 1e-9
    K = np.where(z, b*w[None], (w[None]-w[:, None])/np.where(z, 1, d)); m = [np.real(np.diag(o)@w) for o in O]
    return np.array([[np.real(np.sum(K*O[i]*O[j].T))-b*m[i]*m[j] for j in range(N)] for i in range(N)])

def _vpair_rpa(X, q, bonds=(), pos=None, g=2.):
    """crystal of clusters, sites of one cluster at pos: chi(q) per site and the largest eigenvalue of -chi J(q).
    bonds: (a, b, displacement of the cluster, J), each bond once; M_a(R) ~ exp(iqR) gives J_ab(q) = sum J exp(+iq.d)"""
    import numpy as np
    n = len(X); q = np.atleast_1d(np.asarray(q, float)); pos = np.outer(np.arange(n), np.eye(len(q))[0]) if pos is None else np.asarray(pos, float)
    J = np.zeros((n, n), complex)
    for a, b, d, x in bonds: p = np.exp(1j*np.dot(q, np.atleast_1d(d))); J[a, b] += x*p/g**2; J[b, a] += x*p.conj()/g**2
    v = np.exp(1j*pos@q); M = np.linalg.solve(np.eye(n)+X@J, X)
    return float(np.real(v.conj()@M@v))/n, float(np.linalg.eigvals(-X@J).real.max())

def _vpair_spec(l1=2, **k):
    import equipoise as eq
    return eq.SpinModelSpec(family="heisenberg_xyz_chain", l1=l1, bc_x="open", metadata={"energy_unit": "meV"}, **k)

def _vpair_sect(T, l1=2, g=None, **k):
    import numpy as np, equipoise as eq
    return eq.SectorResolvedThermalSolver(eq.SectorDecomposition.from_u1_sz(_vpair_spec(l1, **k), **({} if g is None else dict(g_tensor=g*np.eye(3))))).solve(
        np.atleast_1d(np.asarray(T, float)), method="exact_sector_lehmann", include_van_vleck=False)

def _vpair_tn(lam, lo=.3, hi=200.):
    """temperature at which the largest eigenvalue lam(T) crosses 1"""
    for _ in range(45):
        m = math.sqrt(lo*hi); lo, hi = (m, hi) if lam(m) > 1 else (lo, m)
    return lo

def _vpair_mu(E, kT, n):
    """chemical potential for n electrons per site (both spins)"""
    import numpy as np
    lo, hi = E.min()-40*kT, E.max()+40*kT
    for _ in range(100):
        m = (lo+hi)/2; lo, hi = (m, hi) if 2*np.mean(.5*(1-np.tanh((E-m)/2/kT))) < n else (lo, m)
    return lo

def _vpair_chi0(nk, kT, n, tp, om=(0.,)):
    """(mu, chi0(q, i Om)) per spin on an nk x nk mesh, direct Lindhard sum over the irreducible q"""
    import numpy as np
    c = np.cos(2*np.pi*np.arange(nk)/nk); E = -2*(c[:, None]+c[None])-4*tp*c[:, None]*c[None]; mu = _vpair_mu(E, kT, n); x = E-mu; f = .5*(1-np.tanh(x/2/kT)); C = np.zeros((len(om), nk, nk))
    for i in range(nk//2+1):
        for j in range(i+1):
            d = np.roll(x, (-i, -j), (0, 1))-x; a = f-np.roll(f, (-i, -j), (0, 1)); z = abs(d) < 1e-8; dz = np.where(z, 1, d)
            for m, w in enumerate(om):
                v = np.mean(np.where(z, f*(1-f)/kT if w == 0 else 0., a*dz/(dz*dz+w*w)))
                for p in (i, -i):
                    for q in (j, -j): C[m, p, q] = C[m, q, p] = v
    return mu, C

def _vpair_orbit(E, tp, N):
    """N points on the closed contour e = E at equal steps of cyclotron time (dk/dtau = z x v, so dl/|v| = dtau), and the weight dtau/(2 pi)^2 of a point"""
    import numpy as np
    c = np.pi if E > 4*tp else 0.; g = lambda s: -4*np.cos(s)-4*tp*np.cos(s)**2-E; lo, hi = 0., np.pi
    for _ in range(60): m = (lo+hi)/2; lo, hi = (m, hi) if g(m) < 0 else (lo, m)
    F = lambda p: np.array([-2*np.sin(p[1])-4*tp*np.cos(p[0])*np.sin(p[1]), 2*np.sin(p[0])+4*tp*np.sin(p[0])*np.cos(p[1])])
    def step(p, h): a = F(p); b = F(p+h/2*a); d = F(p+h/2*b); return p+h/6*(a+2*b+2*d+F(p+h*d))
    # a quarter of the orbit runs from one diagonal to the next; the others follow by rotation about the centre
    p = np.array([lo, lo]); h = .01; t = 0.; u0 = p-c
    side = lambda p: float((p-c)@u0)
    while side(step(p, h)) > 0: p = step(p, h); t += h
    a, b = 0., h
    for _ in range(50): m = (a+b)/2; a, b = (m, b) if side(step(p, m)) > 0 else (a, m)
    t += a; n4 = N//4; m = max(1, int(np.ceil(t/n4/.012))); h = t/n4/m; p = np.array([lo, lo]); out = []
    for _ in range(n4):
        out.append(p-c)
        for _ in range(m): p = step(p, h)
    q = np.array(out); return np.concatenate([q, q@np.array([[0, 1], [-1, 0]]), -q, q@np.array([[0, -1], [1, 0]])])+c, t/n4/(2*np.pi)**2

def _vpair_bil(C, q):
    """bilinear interpolation of a periodic mesh function (last two axes) at q[..., 2]"""
    import numpy as np
    n = C.shape[-1]; x = (q/(2*np.pi)*n) % n; i = np.floor(x).astype(int); f = x-i; g = lambda a, b: C[..., (i[..., 0]+a) % n, (i[..., 1]+b) % n]
    return (1-f[..., 0])*((1-f[..., 1])*g(0, 0)+f[..., 1]*g(0, 1))+f[..., 0]*((1-f[..., 1])*g(1, 0)+f[..., 1]*g(1, 1))

def _vpair_lam(C, mu, tp, U, N=320):
    """largest singlet eigenvalue of the static RPA gap equation on the Fermi contour, V = U + 3/2 U^2 chi_s - 1/2 U^2 chi_c"""
    import numpy as np
    k, w = _vpair_orbit(mu, tp, N); C = C[0]; V = U+1.5*U*U*C/(1-U*C)-.5*U*U*C/(1+U*C)
    K = .5*(_vpair_bil(V, k[:, None]-k[None])+_vpair_bil(V, k[:, None]+k[None])); return float(np.linalg.eigvalsh(-w*(K+K.T)/2)[-1])

def _vpair_eliash(kT, n, tp, U, M, nk=48, N=160):
    """largest eigenvalue of the linearised Eliashberg equation on the Fermi contour with M positive Matsubara frequencies, mass renormalisation included (one band, singlet)"""
    import numpy as np
    mu, C = _vpair_chi0(nk, kT, n, tp, 2*np.pi*kT*np.arange(2*M)); k, w = _vpair_orbit(mu, tp, N); s, c = C/(1-U*C), C/(1+U*C)
    d, p = k[:, None]-k[None], k[:, None]+k[None]; V = U+1.5*U*U*s-.5*U*U*c; G = .5*(_vpair_bil(V, d)+_vpair_bil(V, p)); Zk = _vpair_bil(1.5*U*U*s+.5*U*U*c-U*U*C, d).sum(2)*w
    r = np.arange(M); a, b = abs(r[:, None]-r[None]), r[:, None]+r[None]+1; om = (2*r+1)*np.pi*kT; Z = 1+(np.pi*kT/om)[:, None]*(Zk[a]-Zk[b]).sum(1); S = np.sqrt(w/(om[:, None]*Z))
    x = np.random.default_rng(0).normal(size=(M, N)); K = G[a]+G[b]; y = lambda x: -np.pi*kT*S*np.einsum("mnij,nj->mi", K, S*x, optimize=True)
    Q = [x/np.linalg.norm(x)]; T = np.zeros((26, 26))
    for i in range(26):
        v = y(Q[i])
        for _ in range(2):
            for j, q in enumerate(Q): t = np.sum(q*v); T[j, i] += t; v = v-t*q
        nv = np.linalg.norm(v)
        if i < 25: T[i+1, i] = nv; Q.append(v/nv)
    return float(np.linalg.eigvalsh(np.triu(T)+np.triu(T, 1).T)[-1]), float((Z[0]).mean())

def _vpair_nmr(kT, n, tp, U, sites, nk=64, N=320, unit=.3, gamma=10.):
    """1/(T1 T) in 1/(s K) without any broadening: sum_R W_R pi int dE (-f'(E)) G_R(E)^2 with G_R(E) = sum_k delta(E - e_k) cos k.R taken on the orbit of energy E,
    W(q) = |F(q)|^2/(1 - U chi0(q))^2; sites = [(label, [(A, R), ...])]; the energy grid is refined at the van Hove energy"""
    import numpy as np
    mu, C = _vpair_chi0(nk, kT, n, tp); q = 2*np.pi*np.arange(nk)/nk; r = np.fft.fftfreq(nk, 1/nk); ev = 4*tp; lo, hi = max(mu-11*kT, -3.98-4*tp), min(mu+11*kT, 3.98-4*tp)
    x, w = np.polynomial.legendre.leggauss(18); x, w = (x+1)/2, w/2; S = 0
    for a, b in (((ev, lo), (ev, hi)) if lo < ev < hi else ((lo, hi),)):
        for y, z in zip(x, w):
            E, z = (a+(b-a)*y**3, z*abs(b-a)*3*y*y) if lo < ev < hi else (a+(b-a)*y, z*(b-a))
            m = 1/(4*kT*np.cosh((E-mu)/2/kT)**2)
            if m*kT > 1e-6: k, d = _vpair_orbit(E, tp, N); S = S+np.pi*z*m*(d*np.real(np.exp(1j*np.outer(r, k[:, 0]))@np.exp(1j*np.outer(r, k[:, 1])).T))**2
    pre = (KB/6.582119569e-16)*(2*4.135667696e-15*gamma*1e6/unit)**2; out = {}
    for l, s in sites:
        F = sum(A*np.exp(-1j*(q[:, None]*R[0]+q[None]*R[1])) for A, R in s); out[l] = pre*float(np.sum(np.real(np.fft.ifft2(abs(F)**2/(1-U*C[0])**2))*S))
    return out

def _vpair_ann(N, n):
    """annihilation operators c_i from the n-particle to the (n-1)-particle states of N sites, as dense matrices, and the occupation numbers of the n-particle states"""
    import numpy as np, itertools
    st = [sum(1 << i for i in c) for c in itertools.combinations(range(N), n)]; lo = {sum(1 << i for i in c): k for k, c in enumerate(itertools.combinations(range(N), n-1))} if n else {}
    A = np.zeros((N, max(len(lo), 1), len(st)))
    for k, s in enumerate(st):
        for i in range(N):
            if s >> i & 1: A[i, lo[s ^ (1 << i)], k] = (-1)**bin(s & ((1 << i)-1)).count("1")
    return A, np.array([[s >> i & 1 for i in range(N)] for s in st], float).reshape(len(st), N)

def _vpair_hub(N, nu, nd, T, U, V=(), J=(), h=0., nst=1, seed=0):
    """lowest state(s) of H = sum T_ij c+_i c_j (T symmetric, site energies on the diagonal) + U n_up n_dn + sum V n_i n_j + sum J S_i.S_j - sum h_i S^z_i.
    Returns (E0, X, tools) with X[up, dn]; own Lanczos with full reorthogonalisation"""
    import numpy as np
    A, a = _vpair_ann(N, nu); B, b = _vpair_ann(N, nd); cc = lambda O, i, j: O[i].T@O[j]
    Tu = sum(T[i, j]*cc(A, i, j) for i in range(N) for j in range(N) if T[i, j]) + np.zeros((len(a),)*2); Td = sum(T[i, j]*cc(B, i, j) for i in range(N) for j in range(N) if T[i, j]) + np.zeros((len(b),)*2)
    n = a[:, None]+b[None]; m = (a[:, None]-b[None])/2; D = (a*(np.ones(N)*U))@b.T-(m*(np.ones(N)*h)).sum(2)
    for i, j, v in V: D = D+v*n[:, :, i]*n[:, :, j]
    for i, j, v in J: D = D+v*m[:, :, i]*m[:, :, j]
    def flip(i, j, X): return -cc(A, i, j)@X@cc(B, j, i).T          # S+_i S-_j for i != j
    def mul(X):
        Y = Tu@X+X@Td.T+D*X
        for i, j, v in J: Y = Y+v/2*(flip(i, j, X)+flip(j, i, X))
        return Y
    X = np.random.default_rng(seed).normal(size=D.shape); Q = [X/np.linalg.norm(X)]; al, be = [], []
    for _ in range(min(140, D.size)):
        W = mul(Q[-1]); al.append(float(np.sum(W*Q[-1])))
        for _k in (0, 1):
            for q in Q: W = W-np.sum(q*W)*q
        w = float(np.linalg.norm(W))
        if w < 1e-9: break
        be.append(w); Q.append(W/w)
    k = len(al); e, v = np.linalg.eigh(np.diag(al)+np.diag(be[:k-1], 1)+np.diag(be[:k-1], -1)); X = sum(c*q for c, q in zip(v[:, 0], Q[:k]))
    def SS(i, j): return float(np.sum(m[:, :, i]*m[:, :, j]*X*X)+.5*np.sum(X*(flip(i, j, X)+flip(j, i, X))))
    def pair(p, q):
        """connected singlet pair correlation <D+_p D_q> of the bonds p, q, D_ij = (c_iu c_jd + c_ju c_id)/sqrt 2, minus its product (Wick) part"""
        f = lambda s: (A[s[0]]@X@B[s[1]].T+A[s[1]]@X@B[s[0]].T)/math.sqrt(2); ru = lambda i, j: np.sum((A[i]@X)*(A[j]@X)); rd = lambda i, j: np.sum((X@B[i].T)*(X@B[j].T)); (i, j), (k, l) = p, q
        return float(np.sum(f(p)*f(q))-.5*(ru(i, k)*rd(j, l)+ru(i, l)*rd(j, k)+ru(j, k)*rd(i, l)+ru(j, l)*rd(i, k)))
    return float(e[0]), X, dict(SS=SS, pair=pair, docc=lambda i: float(np.sum(a[:, i][:, None]*b[:, i][None]*X*X)))

def _vpair_layers(lx, ly, nl, t=1., ty=None, tp=0., tz=0., eps=(0., 0., 0.)):
    """open lx x ly x nl cluster: hopping matrix, in-plane bonds (x, then y), rungs"""
    import numpy as np
    I = lambda x, y, l: l*lx*ly+y*lx+x; N = lx*ly*nl; T = np.zeros((N, N)); ty = t if ty is None else ty
    bx = [(I(x, y, l), I(x+1, y, l)) for l in range(nl) for y in range(ly) for x in range(lx-1)]; by = [(I(x, y, l), I(x, y+1, l)) for l in range(nl) for y in range(ly-1) for x in range(lx)]
    dg = [(I(x, y, l), I(x+1, y+s, l)) for l in range(nl) for y in range(ly) for x in range(lx-1) for s in (1, -1) if 0 <= y+s < ly]; rg = [(I(x, y, l), I(x, y, l+1)) for l in range(nl-1) for y in range(ly) for x in range(lx)]
    for b, v in ((bx, t), (by, ty), (dg, tp), (rg, tz)):
        for i, j in b: T[i, j] = T[j, i] = -v
    for l in range(nl):
        for i in range(lx*ly): T[l*lx*ly+i, l*lx*ly+i] = eps[l]
    return T, bx, by, rg

def _vpair_search(U=1.5, **k):
    from equipoise import fluctuation_pairing as fp, fluctuation_instability as fi
    kw = {**dict(kT_min=.08, kT_max=.2, density=.85, solver="eliashberg", nk=12, nk_fs=12, target_eigenvalue=.25, n_coarse_steps=2, max_root_evals=3), **k}
    return _vpair_try(lambda: fi.find_pairing_instability_temperature(fp.layered_stack_wannier(n_layers=1, t=1., t_prime=-.2), fp.hubbard_kernel([0], U), **kw))

@check("V16-128", "closed site-resolved RPA formula for coupled dimers with the dimer susceptibilities from an own 4 x 4 diagonalisation (it follows the exact 8-site ring "
       "within 5 %): alternating chains with antiferromagnetic and ferromagnetic coupling, sheets of dimers, bonds given as (displacement, J) and as (displacement, J, site, site), the default list of q")
def _():
    import numpy as np, equipoise as eq
    C = eq.CHI_ION_MEV_TO_EMU_PER_MOL; r = _vpair_rng(1); out = []; ok = True
    cases = [("J=1.5 J'=0.6, default q", 1.5, .6, None, 10., None), ("J=2.2 J'=-0.5", 2.2, -.5, None, 12., [[0.], [.2*np.pi], [np.pi/3], [.7*np.pi], [np.pi]]),
             ("sheet J=2.2 J'=0.5 J''=0.3", 2.2, .5, .3, 12., [[0., 0.], [np.pi/4, .4], [1.9, 2.], [np.pi, np.pi]]),
             ("sheet with named sites J=2 J'=0.6 J''=0.5", 2., .6, .5, 12., [[0., 0.], [np.pi/4, .7], [1.9, 2.]])]
    J = r.uniform(1.5, 2.5); cases.append((f"random J={J:.2f}", J, J*r.uniform(.15, .3), None, J*r.uniform(5, 8), r.uniform(.3, 1.2, 1)[:, None]))
    for nm, J, Jp, Jt, T, qs in cases:
        d2 = Jt is not None; b = [((s*2., 0.) if d2 else (s*2.,), Jp) for s in (1, -1)] + ([((0., s), Jt) for s in (1., -1.)] if d2 else [])
        o = [(1, 0, (2., 0.) if d2 else 2., Jp)] + ([(s, s, (0., 1.), Jt/2) for s in (0, 1)] if d2 else [])
        if "named" in nm: b = [((2., 0.), Jp, 1, 0), ((-2., 0.), Jp, 0, 1), ((0., 1.), .5, 0, 1), ((0., -1.), .5, 1, 0)]; o = [(1, 0, (2., 0.), Jp), (0, 1, (0., 1.), .5)]
        c = eq.cluster_perturbation_susceptibility(_vpair_sect(T, J=J), b, q_vectors=qs, strict=False); X = _vpair_chi(2, [(0, 1, J)], T)
        own = np.array([_vpair_rpa(X, q, o)[0] for q in c.q_vectors])
        x = c.chi_cpt_emu_per_mol[0, :, 2, 2]/C; e = abs(x/own-1); i = int(np.argmax(e)); ok &= bool(np.all(e < .01))
        out.append(f"{nm}: worst of {len(own)} q at q/pi={np.round(c.q_vectors[i]/np.pi, 3).tolist()}: {x[i]:.4f} (exact {own[i]:.4f})")
    return ok, "; ".join(out)

@check("V16-129", "own 4 x 4 diagonalisation of the dimer, staggered susceptibility per site chi(q=pi) for x and z: ferromagnetic, Ising-like and XY-like dimers, dimers in a "
       "field (refusal ok); isotropic antiferromagnetic dimer without field as control")
def _():
    import numpy as np, equipoise as eq
    C = eq.CHI_ION_MEV_TO_EMU_PER_MOL; r = _vpair_rng(2); out = []; ok = True
    cases = [("AF J=1.7", dict(J=1.7), 1.7, 0., 5.), ("FM J=-2.2", dict(J=-2.2), -2.2, 0., 12.), ("XXZ (1,1,1.8)", dict(Jx=1., Jy=1., Jz=1.8), (1., 1., 1.8), 0., 2.),
             ("XXZ (2,2,0.4)", dict(Jx=2., Jy=2., Jz=.4), (2., 2., .4), 0., 5.), ("AF J=1 in a field h=1.6", dict(J=1., hz=1.6), 1., 1.6, 2.)]
    J = -r.uniform(1., 3.); cases.append((f"random FM J={J:.2f}", dict(J=J), J, 0., abs(J)*r.uniform(3, 6))); J, h = r.uniform(1., 2.), r.uniform(.5, .9)
    cases.append((f"random AF J={J:.2f} h={h*J:.2f}", dict(J=J, hz=h*J), J, h*J, 3.*J))
    for nm, kw, Jv, hz, T in cases:
        z, why, _w = _vpair_try(lambda: eq.cluster_perturbation_susceptibility(_vpair_sect(T, **kw), [([2.], 1e-9), ([-2.], 1e-9)], q_vectors=[[0.], [np.pi]], strict=False))
        own = [_vpair_rpa(_vpair_chi(2, [(0, 1, Jv)], T, a, hz), np.pi)[0] for a in (0, 2)]
        if z is None: ok &= nm[:2] != "AF" or "h=" in nm; out.append(f"{nm}: {why}"); continue
        x = [z.chi_bare_emu_per_mol[0, 1, a, a]/C for a in (0, 2)]; ok &= all(abs(p/o-1) < .01 for p, o in zip(x, own))
        out.append(f"{nm}: x {x[0]:.3f} z {x[1]:.3f} (exact {own[0]:.3f}, {own[1]:.3f})")
    return ok, "; ".join(out)

@check("V16-130", "definition of the magnetic moment, mu = g S: a coupling J between spins is a coupling J/g^2 between moments, so exchange_acts_on='moment' and 'spin' must give "
       "the same chi(q) and T_N; numbers from the closed RPA formula with an own dimer diagonalisation")
def _():
    import numpy as np, equipoise as eq
    C = eq.CHI_ION_MEV_TO_EMU_PER_MOL; r = _vpair_rng(3); out = []; ok = True; J3 = r.uniform(1.5, 2.5)
    for nm, J, Jp, T, g in (("J=2.2 J'=0.5 g=2", 2.2, .5, 12., 2.), ("J=1.6 J'=-0.3 g=2.3", 1.6, -.3, 8., 2.3), (f"random J={J3:.2f} g=2.1", J3, .2*J3, 5*J3, 2.1)):
        res = _vpair_sect(T, g=g, J=J); X = _vpair_chi(2, [(0, 1, J)], T, g=g); own = [_vpair_rpa(X, q, [(1, 0, 2., Jp)], g=g)[0] for q in (0., np.pi)]
        x = {}
        for m, f in (("spin", 1.), ("moment", g**-2)):
            c = eq.cluster_perturbation_susceptibility(res, [([2.], Jp*f), ([-2.], Jp*f)], q_vectors=[[0.], [np.pi]], strict=False, g_tensor=g, exchange_acts_on=m)
            x[m] = c.chi_cpt_emu_per_mol[0, :, 2, 2]/C; ok &= bool(np.all(abs(x[m]/own-1) < .01))
        out.append(f"{nm}: chi(0), chi(pi) spin {x['spin'][0]:.4f} {x['spin'][1]:.4f}, moment {x['moment'][0]:.4f} {x['moment'][1]:.4f} (exact {own[0]:.4f} {own[1]:.4f})")
    Ts = np.array([40., 25., 18., 14., 12., 10., 8., 6.]); b = lambda f: [(tuple(float(s*(i == a)) for i in range(3)), 1.1*f) for a in range(3) for s in (1, -1)]
    tn = _vpair_tn(lambda T: _vpair_rpa(_vpair_chi(2, [(0, 1, 2.)], T), [np.pi]*3, [(s, s, np.eye(3)[a], .55) for a in range(3) for s in (0, 1)])[1])
    t = [eq.cluster_perturbation_susceptibility(_vpair_sect(Ts, J=2.), b(f), strict=False, exchange_acts_on=m).estimated_neel_temperature_K for m, f in (("spin", 1.), ("moment", .25))]
    ok &= all(z is not None and abs(z/tn-1) < .02 for z in t); return ok, "; ".join(out) + f"; T_N of a cubic lattice of dimers: spin {t[0]}, moment {t[1]} K (exact {tn:.2f})"

@check("V16-131", "definition of bonds_normalization='per_ion': the same couplings divided by the number of ions must give the same chi(q); numbers from the closed RPA formula "
       "with an own dimer diagonalisation")
def _():
    import numpy as np, equipoise as eq
    C = eq.CHI_ION_MEV_TO_EMU_PER_MOL; r = _vpair_rng(4); out = []; ok = True; J3 = r.uniform(1.5, 2.5)
    for nm, J, Jp, T in (("J=2.2 J'=0.5", 2.2, .5, 12.), ("J=1.4 J'=-0.4", 1.4, -.4, 7.), (f"random J={J3:.2f}", J3, .25*J3, 5*J3)):
        res = _vpair_sect(T, J=J); X = _vpair_chi(2, [(0, 1, J)], T); qs = [0., np.pi/2, np.pi]; own = np.array([_vpair_rpa(X, q, [(1, 0, 2., Jp)])[0] for q in qs])
        x = [eq.cluster_perturbation_susceptibility(res, [([2.], Jp*f), ([-2.], Jp*f)], q_vectors=[[q] for q in qs], strict=False, bonds_normalization=m).chi_cpt_emu_per_mol[0, :, 2, 2]/C
             for m, f in (("per_cluster", 1.), ("per_ion", .5))]
        ok &= all(bool(np.all(abs(y/own-1) < .01)) for y in x); out.append(f"{nm}, q = 0, pi/2, pi: per_cluster {np.round(x[0], 4).tolist()}, per_ion {np.round(x[1], 4).tolist()} (exact {np.round(own, 4).tolist()})")
    return ok, "; ".join(out)

@check("V16-132", "own exact diagonalisation of the same cluster (lowest state, spin correlation of an in-plane bond): the cluster result of compare_weak_and_strong_pairing for a model with "
       "V_intra, or with layer_fields (refusal, warning or an extra caveat ok for the fields); V_perp and layer potentials as controls; compare_rpa_with_cluster_ed "
       "with fields must name them too")
def _():
    import numpy as np
    from equipoise import fluctuation_pairing as fp
    from equipoise.multilayer_hubbard import MultilayerHubbardModel as M
    r = _vpair_rng(11); out = []; ok = True; n0 = None; V = round(r.uniform(1., 2.5), 2)
    for nm, sh, ne, U, tz, kw in (("no extra term", (2, 1), 1, 5., .6, {}), ("V_perp=1.5", (2, 1), 1, 5., .6, dict(V_perp=1.5)), ("layer potentials (0, 1.2)", (2, 1), 1, 5., .6, dict(layer_potentials=(0., 1.2))),
            ("V_intra=2, 2x1x2", (2, 1), 1, 5., .6, dict(V_intra=2.)), (f"V_intra={V}, 2x2x2", (2, 2), 2, 6.5, .45, dict(V_intra=V)), ("layer_fields (2, -2)", (2, 1), 1, 5., .6, dict(layer_fields=(2., -2.)))):
        T, bx, by, rg = _vpair_layers(*sh, 2, tz=tz, eps=kw.get("layer_potentials", (0., 0.))); N = len(T); h = np.repeat(kw.get("layer_fields", (0., 0.)), N//2)
        own = _vpair_hub(N, ne, ne, T, U, V=[(i, j, kw.get("V_intra", 0.)) for i, j in bx+by]+[(i, j, kw.get("V_perp", 0.)) for i, j in rg], h=h)[2]["SS"]; own = np.mean([own(i, j) for i, j in bx+by])
        z, why, w = _vpair_try(lambda: fp.compare_weak_and_strong_pairing(M(*sh, 2, t=1., t_perp=tz, U=U, n_up=ne, n_down=ne, **kw), include_flex=False, include_eliashberg=False, cluster_temperature_K=6., exact_dim_threshold=5000))
        if z is None: ok &= "fields" in nm; out.append(f"{nm}: {why}"); continue
        x = z["strong_coupling"]["cluster_ftlm"]["mean_inplane_spin_corr"]; nc = len(z["caveats"])+len(w); n0 = nc if n0 is None else n0; told = nc > n0
        ok &= abs(x-own) < 2e-3 or (told and "fields" in nm); out.append(f"{nm}: {x:.4f} (exact {own:.4f}){' with a caveat' if told else ''}")
    m = lambda **k: M(2, 1, 2, t=1., t_perp=.6, U=5., n_up=1, n_down=1, **k); c = []
    for nm, kw in (("no field", {}), ("layer_fields", dict(layer_fields=(2., -2.))), ("hz", dict(hz=1.5))):
        z, why, w = _vpair_try(lambda: fp.compare_rpa_with_cluster_ed(m(**kw), kT=.2, nk=12, nk_fs=12)); c.append(-1 if z is None else len(z["caveats"])+len(w))
        if kw: ok &= c[-1] == -1 or c[-1] > c[0]
    return ok, "S.S in the plane: " + "; ".join(out) + f"; compare_rpa_with_cluster_ed, whose RPA has no fields: number of caveats {c} for no field, layer_fields, hz"

@check("V16-133", "own exact diagonalisation of the 2 x 2 x 2 cluster with 4 electrons: strong_coupling['hubbard_ed'] for a Wannier model with a layer potential, V, V_perp, or with t_y != t_x or U "
       "different per layer (refusal, warning, extra caveat or no hubbard_ed entry ok for the last two); strong_coupling['tj_ed'] may not be the one of the plain bilayer (extra caveat or no entry ok); the plain bilayer as control")
def _():
    import numpy as np, equipoise as eq
    from equipoise import fluctuation_pairing as fp
    r = _vpair_rng(12); out = []; ok = True; n0 = t0 = None; e = round(r.uniform(1.2, 2.2), 2); base = fp.layered_stack_wannier(t=100., t_prime=0., n_layers=2, t_perp=60.); K0 = fp.hubbard_kernel([0, 1], 500.)
    def mod(f): H = base.h_r_meV.copy(); f(H); return eq.WannierTightBinding(base.num_wann, base.r_vectors, base.ndegen, H, list(base.orbital_site_indices), list(base.orbital_labels))
    at = lambda R: [i for i, x in enumerate(base.r_vectors) if tuple(x) == R][0]
    def pot(H): H[at((0, 0, 0)), 1, 1] += 100*e*base.ndegen[at((0, 0, 0))]
    def ani(H): H[at((0, 1, 0))] *= .5; H[at((0, -1, 0))] *= .5
    KV = fp.with_intersite_terms(K0, density_bonds=[(l, l, R, 150.) for l in (0, 1) for R in ((1, 0), (0, 1))]+[(0, 1, (0, 0), 200.)])
    for nm, w, k, kw, soft in (("plain", base, K0, {}, 0), (f"layer potential {e} t", mod(pot), K0, dict(eps=(0., e)), 0), ("V = 1.5 t, V_perp = 2 t", base, KV, dict(V=1.5, Vp=2.), 0),
                               ("t_y = t_x/2", mod(ani), K0, dict(ty=.5), 1), ("U = t and 9 t", base, fp.hubbard_kernel([0, 1], [100., 900.]), dict(U=[1.]*4+[9.]*4), 1)):
        T, bx, by, rg = _vpair_layers(2, 2, 2, ty=kw.get("ty"), tz=.6, eps=kw.get("eps", (0., 0.))); S = _vpair_hub(8, 2, 2, T, np.array(kw.get("U", 5.)), V=[(i, j, kw.get("V", 0.)) for i, j in bx+by]+[(i, j, kw.get("Vp", 0.)) for i, j in rg])[2]["SS"]
        own = [np.mean([S(i, j) for i, j in b]) for b in (bx+by, rg)]
        z, why, wr = _vpair_try(lambda: fp.compare_weak_and_strong_pairing(w, k, density=1., include_tj=True, nk_rpa=10, nk_fs=10, include_flex=False, include_eliashberg=False, cluster_temperature_K=10., exact_dim_threshold=2000))
        if z is None or not z["strong_coupling"].get("hubbard_ed"): ok &= bool(soft); out.append(f"{nm}: {why or 'no hubbard_ed entry'}"); continue
        h = z["strong_coupling"]["hubbard_ed"]; x = [h["mean_intralayer_nn_spin_corr"], h["mean_interlayer_rung_spin_corr"]]; nc = len(z["caveats"])+len(wr); n0 = nc if n0 is None else n0; told = nc > n0
        ok &= max(abs(a-b) for a, b in zip(x, own)) < 2e-3 or (told and bool(soft))
        tj = z["strong_coupling"].get("tj_ed"); y = None if not tj else [tj["mean_intralayer_nn_spin_corr"], tj["mean_interlayer_rung_spin_corr"]]; t0 = y if t0 is None else t0; same = y is not None and nm != "plain" and max(abs(a-b) for a, b in zip(y, t0)) < 1e-6
        ok &= not same or told; out.append(f"{nm}: {x[0]:.4f} {x[1]:.4f} (exact {own[0]:.4f} {own[1]:.4f}){' with a caveat' if told else ''}{', t-J entry as for the plain bilayer' if same else ''}")
    return ok, "S.S in the plane and on the rung: " + "; ".join(out)

@check("V16-134", "own exact diagonalisation, connected singlet pair correlations of the plaquette (d wave: x and y bonds with opposite sign; extended s: same sign) and between rungs: strong_dominant_regime "
       "may not say d wave when extended s is larger or when no plaquette exists, nor interlayer s+- when the rung correlation is negative; clusters where the d wave or the pairs between rungs are clearly largest as controls")
def _():
    import numpy as np
    from equipoise import fluctuation_pairing as fp
    from equipoise.multilayer_hubbard import MultilayerHubbardModel as M
    out = []; ok = True; kw = dict(include_flex=False, include_eliashberg=False)
    def own(nl, ne, U, tz, J):
        T, bx, by, rg = _vpair_layers(2, 2, nl, tz=tz); P = _vpair_hub(4*nl, ne, ne, T, U, J=[(i, j, J) for i, j in rg] if J else ())[2]["pair"]; d = s = 0.
        for l in range(nl): C = np.array([[P(p, q) for q in bx[2*l:2*l+2]+by[2*l:2*l+2]] for p in bx[2*l:2*l+2]+by[2*l:2*l+2]]); g = np.array([.5, .5, -.5, -.5]); d += float(g@C@g)/nl; s += float(C.sum())/4/nl
        return d, s, float(np.mean([P(rg[a], rg[b]) for a, b in ((0, 1), (2, 3), (0, 2), (1, 3))])) if nl > 1 else -1.
    r = _vpair_rng(13); tz = round(r.uniform(.08, .3), 2)
    for nl, ne, U, t, J in ((2, 3, 4., .1, 0.), (2, 3, 8., .6, 1.5), (2, 3, 8., tz, 0.), (2, 3, 8., 2.5, 0.), (1, 1, 6., 0., 0.)):
        d, s, g = own(nl, ne, U, t, J)
        z = fp.compare_weak_and_strong_pairing(M(2, 2, 2, t=1., t_perp=t, U=U, J_perp=J, n_up=ne, n_down=ne), **kw) if nl > 1 else fp.compare_weak_and_strong_pairing(fp.layered_stack_wannier(t=100., t_prime=0., n_layers=1),
            fp.hubbard_kernel([0], 100.*U), density=ne/2, nk_rpa=10, nk_fs=10, cluster_temperature_K=20., **kw)
        x = str(z["strong_dominant_regime"]); best = max(d, s, g); ok &= x == "d_wave_intralayer" if d == best and d > .01 else x == "s_pm_interlayer" if g == best and g > .01 else not (x == "d_wave_intralayer" or (x == "s_pm_interlayer" and g <= 0))
        out.append(f"{nl} layer(s), {2*ne} electrons, U={U} t_perp={t}{f' J_perp={J}' if J else ''}: {x} (exact d {d:.3f}, extended s {s:.3f}" + (f", rung {g:.3f})" if nl > 1 else ")"))
    z = fp.compare_weak_and_strong_pairing(fp.layered_stack_wannier(t=100., t_prime=-20., n_layers=1), fp.hubbard_kernel([0], 600.), density=1., nk_rpa=10, nk_fs=10, cluster_temperature_K=100., cluster_shape=(2, 1), **kw)
    ok &= z["strong_dominant_regime"] not in ("d_wave_intralayer", "s_pm_interlayer") and not z["regimes_consistent"]
    out.append(f"2 x 1 sites, no plaquette: {z['strong_dominant_regime']}, consistent={z['regimes_consistent']}"); return ok, "; ".join(out)

@check("V16-135", "site-resolved RPA with own diagonalisation of the cluster: T_N of a cubic lattice of dimers or 4-site chains and chi(pi) of an alternating chain must not depend on "
       "the solver that gave the cluster susceptibility (refusal or warning ok); single spins (k_B T_N = z J S(S + 1)/3) and the sector solver for dimers as controls (no warning except the one about the instability)")
def _():
    import numpy as np, equipoise as eq
    C = eq.CHI_ION_MEV_TO_EMU_PER_MOL; r = _vpair_rng(5); out = []; ok = True; J = r.uniform(1.4, 2.2); Jp = .6*J; T = J*np.array([30., 20., 14., 10., 8., 7., 6., 5., 4., 3., 2.]); g2 = 2*np.eye(3)
    b6 = lambda x: [(tuple(float(s*(i == a)) for i in range(3)), x) for a in range(3) for s in (1, -1)]
    tn = lambda n, J, x: _vpair_tn(lambda t: _vpair_rpa(_vpair_chi(n, [(i, i+1, J) for i in range(n-1)], t), [np.pi]*3, [(s, s, np.eye(3)[a], x/n) for a in range(3) for s in range(n)])[1])
    def ask(nm, ex, fn, get, control=False, tol=.03):
        nonlocal ok
        z, why, w = _vpair_try(fn)
        if z is None: ok &= not control; out.append(f"{nm}: {why}"); return
        x = get(z); told = len(w) > 0 or len(z.warnings) > (0 if z.is_paramagnetic_stable else 1); good = x is not None and abs(x/ex-1) < tol
        ok &= good and not told if control else good or told; out.append(f"{nm}: {x if x is None else round(float(x), 3)}{' with a warning' if told else ''} (exact {ex:.3f})")
    Tn = lambda z: z.estimated_neel_temperature_K; cp = eq.cluster_perturbation_susceptibility; e2 = tn(2, J, Jp); dim = _vpair_sect(T, J=J)
    one = np.array([C/(KB*1e3*t)*np.eye(3) for t in (20., 12., 9., 6.)])
    ask("single spins, J=0.4, array", 2*.4*6/4*.5/(KB*1e3), lambda: cp(one, b6(.4), temperatures_K=[20., 12., 9., 6.], strict=False), Tn, True)
    ask(f"T_N of dimers J={J:.2f}, sector solver", e2, lambda: cp(dim, b6(Jp), strict=False), Tn, True)
    ft = eq.run_ftlm_thermodynamics(_vpair_spec(J=J), T, energy_unit="meV", g_tensor=g2); dy = eq.exact_lehmann_dynamical_spin_correlations(_vpair_spec(J=2.6), np.array([6.]), q_vectors=[[np.pi]], g_tensor=g2, omegas_meV=np.linspace(-14, 14, 801))
    ask("FTLM", e2, lambda: cp(ft, b6(Jp), strict=False), Tn, tol=.1)
    ask("array", e2, lambda: cp(dim.chi_kubo_tensor_emu_per_mol, b6(Jp), temperatures_K=T, cluster_num_sites=2, strict=False), Tn)
    ask("4-site chains J=2, sector solver", tn(4, 2., 2.), lambda: cp(_vpair_sect(T, 4, J=2.), b6(2.), strict=False), Tn)
    X = _vpair_chi(2, [(0, 1, 2.6)], 6.); ch = lambda z: z.chi_cpt_emu_per_mol[0, 0, 2, 2]/C
    ask("chi(pi) of a chain J=2.6 J'=0.7, dynamical result", _vpair_rpa(X, np.pi, [(1, 0, 2., .7)])[0], lambda: cp(dy, [([2.], .7), ([-2.], .7)], strict=False), ch, tol=.1)
    return ok, "; ".join(out)

@check("V16-136", "own diagonalisation of the cluster: the static chi0(q) that the function derives from a dynamical result, on a frequency grid with omega >= 0 only "
       "(refusal ok, or a warning that names the frequency, omega or the grid); a grid from -w to +w as control (no such warning)")
def _():
    import numpy as np, equipoise as eq
    C = eq.CHI_ION_MEV_TO_EMU_PER_MOL; r = _vpair_rng(6); out = []; ok = True; J3 = r.uniform(1., 2.)
    for nm, n, J, T, W in (("dimer J=2.6", 2, 2.6, 15., 10.), ("dimer J=4", 2, 4., 20., 12.), (f"random 3-site chain J={J3:.2f}", 3, J3, 8*J3, 10.)):
        qs = [[0.], [np.pi/2], [np.pi]]; X = _vpair_chi(n, [(i, i+1, J) for i in range(n-1)], T); own = np.array([_vpair_rpa(X, q[0])[0] for q in qs])
        for lab, om in (("-w..w", np.linspace(-W, W, 401)), ("0..w", np.linspace(0, W, 201))):
            z, why, w = _vpair_try(lambda: eq.cluster_perturbation_susceptibility(eq.exact_lehmann_dynamical_spin_correlations(_vpair_spec(n, J=J), np.array([T]), q_vectors=qs,
                g_tensor=2*np.eye(3), omegas_meV=om), [([float(n)], 1e-9), ([-float(n)], 1e-9)], strict=False))
            if z is None: ok &= lab == "0..w"; out.append(f"{nm} {lab}: {why}"); continue
            x = z.chi_bare_emu_per_mol[0, :, 2, 2]/C/own; told = any(k in str(m).lower() for m in [y.message for y in w]+list(z.warnings) for k in ("frequenc", "omega", "grid")); good = bool(np.all(abs(x-1) < .1)); ok &= good or told if lab == "0..w" else good and not told
            out.append(f"{nm} {lab}: chi0/exact {np.round(x, 3).tolist()}{' with a warning' if told else ''}")
    return ok, "; ".join(out)

@check("V16-137", "own 1/(T1 T) without any broadening: orbit integrals of delta(E - e_k) cos k.R, energy grid refined at the van Hove energy; default broadening on a 96 x 96 mesh: right within 10 %, or within 12 % with a warning; "
       "on 32 x 32 and 64 x 64 and for a band insulator (gap 2 t, activated rate) (warning ok); a filling away from the van Hove point as control")
def _():
    import numpy as np
    from equipoise import fluctuation_pairing as fp, fluctuation_nmr as fn
    S = [("M", [(-14., (0, 0))]+[(3.5, r) for r in ((1, 0), (-1, 0), (0, 1), (0, -1))]), ("O", [(6., (0, 0)), (6., (1, 0))])]; nuc = lambda s: [fn.NuclearSite(l, 10., [(0, r, a) for a, r in q]) for l, q in s]; out = []; ok = True; ref = {}
    for tp, n, kT, U, nk, kind in ((-.25, .84, .09, 0., 96, "must"), (-.2, .86, .1, .8, 96, "must"), (-.12, .90, .07, 1.2, 64, "warn"), (-.25, .84, .09, 0., 32, "warn"), (-.1, .5, .08, 1., 96, "control")):
        key = (kT, n, tp, U); own = ref[key] = ref.get(key) or _vpair_nmr(*key, S); z = fn.nmr_observables(fp.normal_state(fp.layered_stack_wannier(n_layers=1, t=1., t_prime=tp), nk=nk, kT=kT, density=n), fp.hubbard_kernel([0], U), nuc(S), energy_unit_eV=.3)
        e = [q["inv_T1T_s_inv_K_inv"]/own[q["label"]]-1 for q in z["nuclei"]]; good = all(abs(x) < .10 for x in e); told = len(z["warnings"]) > 0; ok &= good and not told if kind == "control" else good or (told and (kind == "warn" or all(abs(x) < .12 for x in e)))
        out.append(f"t'={tp} n={n} U={U} nk={nk}: " + ", ".join(f"{q['label']} {q['inv_T1T_s_inv_K_inv']:.4f} (exact {own[q['label']]:.4f}, {x:+.0%})" for q, x in zip(z["nuclei"], e)) + (" with a warning" if told else ""))
    kT, D = .12, 5.; ns = fp.normal_state(fp.layered_stack_wannier(n_layers=2, t=1., t_perp=D), nk=96, kT=kT, density=2.); z = fn.nmr_observables(ns, fp.hubbard_kernel([0, 1], 0.), nuc([("X", [(5., (0, 0))])]), energy_unit_eV=.3)
    x, w = np.polynomial.legendre.leggauss(40); s = 1+4*(x+1)**2/4; w = 4*w*(x+1)/2; rho = [_vpair_orbit(v-D, 0., 200)[1]*200 for v in s]
    own = (KB/6.582119569e-16)*(2*4.135667696e-15*1e7/.3)**2*25*2*np.pi*sum(a*(b/2)**2/(4*kT*np.cosh(v/2/kT)**2) for a, b, v in zip(w, rho, s))
    v = z["nuclei"][0]["inv_T1T_s_inv_K_inv"]; told = len(z["warnings"]) > 0; ok &= abs(math.log(v/own)) < .7 or told; return ok, "; ".join(out) + f"; band insulator: {v:.2e} (exact {own:.2e}){' with a warning' if told else ''}"

@check("V16-138", "definition: a field direction of length 0 has no perpendicular plane, so nmr_observables must refuse it (refusal ok); the rate must not depend on the length of the vector, and for an isotropic coupling not on its direction (controls)")
def _():
    import numpy as np
    from equipoise import fluctuation_pairing as fp, fluctuation_nmr as fn
    out = []; ok = True
    for tp, n in ((-.2, .8), (0., .6)):
        ns = fp.normal_state(fp.layered_stack_wannier(n_layers=1, t=1., t_prime=tp), nk=24, kT=.2, density=n); s = [fn.NuclearSite("Cu", 10., [(0, (0, 0), 5.)])]
        f = lambda d: _vpair_try(lambda: fn.nmr_observables(ns, fp.hubbard_kernel([0], 1.2), s, energy_unit_eV=.3, field_direction=d)["nuclei"][0]["inv_T1T_s_inv_K_inv"])
        a, b, c, z = f((0, 0, 1)), f((0, 0, 7.)), f((1., 1., 0)), f((0, 0, 0)); ok &= z[0] is None and abs(b[0]-a[0]) < 1e-9*a[0] and abs(c[0]-a[0]) < 1e-9*a[0]; out.append(f"t'={tp} n={n}: 1/(T1 T) {a[0]:.4g}, field of length 7 {b[0]:.4g}, field along (1,1,0) {c[0]:.4g}, field (0,0,0) {z[1] or '%.4g' % z[0]}")
    return ok, "; ".join(out)

@check("V16-139", "own Lindhard function and own Fermi contour (equal steps of cyclotron time, 320 points, converged to 1e-3): static d-wave eigenvalue of the one-band model near the "
       "van Hove filling, all defaults: right within 10 %, or a warning, or certificate.passed = False; away from that filling (control) right, passed and without a warning")
def _():
    import numpy as np
    from equipoise import fluctuation_pairing as fp
    r = _vpair_rng(7); out = []; ok = True; cases = [(-.15, .90, .06, 1.4), (-.12, .93, .055, 1.3), (-.3, .75, .05, 1.5), (-.18, 1.10, .08, 1.6)]
    tp = -round(r.uniform(.12, .27), 3); c = np.cos(2*np.pi*np.arange(400)/400); e = -2*(c[:, None]+c[None])-4*tp*(1+c[:, None]*c[None])      # energies from the van Hove energy 4t'
    cases.append((tp, round(float(np.mean(1-np.tanh((e-r.uniform(.047, .058))/2/.06))), 3), .06, None))
    for i, (tp, n, kT, U) in enumerate(cases):
        mu, C = _vpair_chi0(64, kT, n, tp); U = round(.8/C.max(), 2) if U is None else U; own = _vpair_lam(C, mu, tp, U)
        z = fp.run_fluctuation_pairing(fp.layered_stack_wannier(n_layers=1, t=1., t_prime=tp), kT=kT, density=n, hubbard_u=U, energy_unit="t"); x = float(z.solution.eigenvalues[0]); c = z.certificate
        good = abs(x/own-1) < .1; told = bool(c.warnings) or not c.passed; ok &= (good and not told) if i == 3 else (good or told)
        out.append(f"t'={tp} n={n} kT={kT} U={U}: {x:.4f} (exact {own:.4f}, {x/own-1:+.0%}), passed={c.passed}, {len(c.warnings)} warnings")
    return ok, "; ".join(out)

@check("V16-140", "own Lindhard function chi0(q, i Omega), own Fermi contour (120 points) and own solution of the documented Eliashberg equation with the same Matsubara frequencies: eigenvalue "
       "of run_linearized_eliashberg and temperature found by find_pairing_instability_temperature with the default nk_fs: right within 10 %, or a warning that names the mesh; a filling away from the van Hove point must be right without such a warning (control)")
def _():
    from equipoise import fluctuation_pairing as fp, fluctuation_eliashberg as fe, fluctuation_instability as fi
    out = []; ok = True; W = lambda tp: fp.layered_stack_wannier(n_layers=1, t=1., t_prime=tp); mesh = lambda w: any("nk_fs" in str(x) or "mesh" in str(x).lower() for x in w)
    for tp, n, kT, U, M, nk in ((-.10, .92, .06, 1.29, 16, 48), (-.12, .93, .055, 1.27, 16, 48), (-.2, 1.15, .1, 1.88, 8, 32)):
        own = _vpair_eliash(kT, n, tp, U, M, nk, 120)[0]; a = fe.run_linearized_eliashberg(fp.normal_state(W(tp), nk=nk, kT=kT, density=n), fp.hubbard_kernel([0], U), n_matsubara=M, n_eig=1, solve_comparison_variants=False)
        x = a["eigenvalues"][0]; good = abs(x/own-1) < .1; told = mesh(a["warnings"]); ok &= good and not told if n > 1 else good or told; out.append(f"t'={tp} n={n}: {x:.4f} (exact {own:.4f}, {x/own-1:+.0%}){' with a warning' if told else ''}")
    tp, n, U = -.15, .89, 1.55
    z = fi.find_pairing_instability_temperature(W(tp), fp.hubbard_kernel([0], U), kT_min=.08, kT_max=.2, density=n, target_eigenvalue=.3, nk=24, n_freq_ref=24, n_coarse_steps=3); x = z.approximation_instability_kT; told = mesh(z.warnings)
    if x is None: return ok and told, "; ".join(out) + f"; search: {z.status}"
    M = min(z.points, key=lambda p: abs(p.kT-x)).n_freq//2; a, b = x, .85*x; la, lb = (_vpair_eliash(k, n, tp, U, M, 24, 80)[0] for k in (a, b))
    for _ in range(2): c = b*math.exp((.3-lb)*math.log(a/b)/(la-lb)); a, la, b, lb = b, lb, c, _vpair_eliash(c, n, tp, U, M, 24, 80)[0]
    ok &= abs(x/b-1) < .1 or told; return ok, "; ".join(out) + f"; search for the eigenvalue 0.3: kT = {x:.4f} (exact {b:.4f}, {x/b-1:+.0%}){' with a warning' if told else ''}"

@check("V16-141", "conservation of the total spin: the hopping does not contain the site positions; for equally spaced sites of a dimerised chain the momentum q = 2 (in units of 2 pi per cell) gives every site the phase 1, "
       "so the transverse response at finite energy is 0 as at q = 0; two layers at different heights, whose distance the model does not contain (refusal, or a warning or note that names the positions ok); explicit positions as control (no such message)")
def _():
    import numpy as np, equipoise as eq
    from equipoise import fluctuation_pairing as fp, broken_symmetry_rpa as b
    msg = lambda z, w: {str(m) for m in [x.message for x in w]+[y for v in vars(z).values() if isinstance(v, (str, list, tuple, dict)) for y in ([v] if isinstance(v, str) else v.values() if isinstance(v, dict) else v)] if "position" in str(m)}
    r = _vpair_rng(20); out = []; ok = True; R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]])
    for t2 in (1., .8, .5, round(r.uniform(.4, .75), 2)):
        w = eq.WannierTightBinding(2, R, np.ones(3, int), np.array([[[0, -1.], [-1, 0]], [[0, 0], [-t2, 0]], [[0, -t2], [0, 0]]]), [0, 1], ["A", "B"])
        h = b.run_sdw_hartree_fock(w, fp.hubbard_kernel([0, 1], 3.5), supercell=(1, 1, 1), pattern="sublattice_afm", kT=.04, density=2., nk_super=(16, 1)); f = lambda q, **k: b.compute_sdw_generalized_rpa(h, [[q, 0]], [.06, .3], eta_broadening=.05, **k)
        ref = float(np.max(f(1., prim_site_positions_frac=[[0, 0], [.5, 0]]).chi_transverse_xx_imag)); ex = float(np.max(abs(f(2., prim_site_positions_frac=[[0, 0], [.5, 0]]).chi_transverse_xx_imag)))/ref
        z, why, wr = _vpair_try(lambda: f(2.)); x = None if z is None else float(np.max(abs(z.chi_transverse_xx_imag)))/ref; plain = msg(*_vpair_try(lambda: f(2., prim_site_positions_frac=[[0, 0], [.5, 0]]))[::2]); told = z is None or bool(msg(z, wr)-plain)
        ok &= ref > 0 and ex < 1e-3 and not plain and (told or x < 1e-3); out.append(f"t2/t1={t2}: {'refused' if x is None else '%.4f' % x}{' with a message' if told and z is not None else ''} (exact 0, explicit positions {ex:.4f})")
    h = b.run_sdw_hartree_fock(fp.layered_stack_wannier(n_layers=2, t=1., t_perp=.8), fp.hubbard_kernel([0, 1], 6.), supercell=(2, 2, 1), pattern="neel", kT=.05, density=2., nk_super=4)
    z, why, wr = _vpair_try(lambda: b.compute_sdw_generalized_rpa(h, [[.5, .5, 1.]], [.1])); told = z is None or bool(msg(z, wr)); ok &= told; out.append(f"bilayer: {'refused' if z is None else 'with a message' if told else 'no message'}")
    return ok, "response at q = 2 divided by the one at the ordering vector q = 1: " + "; ".join(out)

@check("V16-142", "definition of s+-: one sign of the gap on each Fermi-surface sheet, opposite signs on two sheets, unchanged by the lattice rotations; read from the returned gap function "
       "of triangular bilayers and compared with is_s_plus_minus; a square bilayer (s+-), a single layer (d wave) and a layer with one pocket at (pi, 0) and one at (0, pi) of opposite sign (also d wave, not s+-) as controls")
def _():
    import numpy as np, equipoise as eq
    from equipoise import fluctuation_pairing as fp
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [1, 1, 0], [-1, -1, 0]]); out = []; ok = True; r = _vpair_rng(14); tz = round(r.uniform(1.6, 2.), 2)
    def tri(z): H = np.zeros((7, 2, 2)); H[1:] = -np.eye(2); H[0] = [[0, -z], [-z, 0]]; return eq.WannierTightBinding(2, R, np.ones(7, int), H, [0, 1], ["a", "b"])
    for nm, w, n, orb, nk in (("triangular, t_perp=1.6, n=2.3", tri(1.6), 2.3, [0, 1], 18), (f"triangular, t_perp={tz}, n=2.2", tri(tz), 2.2, [0, 1], 18),
                              ("square bilayer, t_perp=1.9", fp.layered_stack_wannier(n_layers=2, t=1., t_perp=1.9), 1.9, [0, 1], 24), ("square layer", fp.layered_stack_wannier(n_layers=1, t=1., t_prime=-.2), .85, [0], 24), ("square layer with two pockets", fp.layered_stack_wannier(n_layers=1, t=.2, t_prime=-1.), .35, [0], 24)):
        z = fp.run_fluctuation_pairing(w, kernel=fp.hubbard_kernel(orb, 2.), kT=.1, density=n, nk=nk, nk_fs=nk, alpha_stoner_target=.85, energy_unit="t"); fs = z.fermi_surface; g = np.real(z.solution.gaps[:, 0]); g = g/abs(g).max()
        m = [float(np.sum((fs.weight*g)[fs.band == b])/np.sum(fs.weight[fs.band == b])) for b in np.unique(fs.band)]; one = all(np.min(g[fs.band == b]*np.sign(x)) > -.02 for b, x in zip(np.unique(fs.band), m))
        ex = bool(one and len(m) == 2 and m[0]*m[1] < 0); lab = z.leading.get("is_s_plus_minus"); ok &= bool(lab) == ex and bool(np.all(np.isfinite(g))); out.append(f"{nm}: mean gap per band {np.round(m, 2).tolist()}, one sign per band {one}: is_s_plus_minus={lab} (right {ex}), label {z.leading['irrep']}")
    return ok, "; ".join(out)

@check("V16-143", "perturbation theory: hopping noise of 3e-6 t to 1e-4 t moves the eigenvalues by the same relative order, so the leading state of the square lattice stays the d wave B1g and the triplet "
       "states stay pairs of Eu states: label as without noise, or a message that the symmetry or point group was lost (warning ok, but not for the model without noise)")
def _():
    import numpy as np, equipoise as eq
    from equipoise import fluctuation_pairing as fp
    r = _vpair_rng(15); out = []; ok = True
    def noisy(w, eps):
        H = w.h_r_meV.copy(); ix = {tuple(x): i for i, x in enumerate(w.r_vectors)}
        for R, i in ix.items():
            j = ix[tuple(-np.array(R))]
            if j >= i: d = eps*r.normal(size=H[i].shape); H[i] = H[i]+((d+d.T)/2 if i == j else d); H[j] = H[i].conj().T
        return eq.WannierTightBinding(w.num_wann, w.r_vectors, w.ndegen, H, list(w.orbital_site_indices), list(w.orbital_labels))
    w1, w2 = fp.layered_stack_wannier(n_layers=1, t=1., t_prime=-.2), fp.layered_stack_wannier(n_layers=2, t=1., t_prime=-.2, t_perp=.5)
    for nm, w, n, ch, orb in (("one layer", w1, .85, "singlet", [0]), ("bilayer", w2, 1.8, "singlet", [0, 1]), ("one layer, triplet", w1, .85, "triplet", [0])):
        for eps in (0., 3e-6, 1e-4):
            z = fp.run_fluctuation_pairing(noisy(w, eps), kernel=fp.hubbard_kernel(orb, 1.3), kT=.1, density=n, nk=16, nk_fs=16, channel=ch, energy_unit="t"); L = z.leading; told = any("symmetr" in str(x).lower() or "point group" in str(x).lower() for x in z.certificate.warnings)
            C2 = z.classification
            good = L["eigenvalues"][0] > 0 and (L["irrep"] == "B1g" and L["degeneracy"] == 1 if ch != "triplet" else L["irrep"] == "Eu" and (L["degeneracy"] == 2 or (eps > 0 and C2[1]["irrep"] == "Eu" and C2[1]["eigenvalues"][0] > .98*L["eigenvalues"][0]))); ok &= good or told if eps > 0 else good and not told; out.append(f"{nm}, noise {eps:g}: {L['irrep']} x{L['degeneracy']}, eigenvalue {L['eigenvalues'][0]:.5f}{' with a message' if told else ''}")
    return ok, "; ".join(out)

@check("V16-144", "choice of the unit cell: the same bilayer with its second layer stored in another cell has the same bands, eigenvalue and pairs, so inter_site_pair_weight must be the same "
       "within 0.03 (a warning that names the unit cell ok); in the usual cell it must stay above 0.7 for the s+- state and below 0.3 for the d wave, without such a warning (control, as in the package's own test)")
def _():
    import numpy as np, equipoise as eq
    from equipoise import fluctuation_pairing as fp
    out = []; ok = True; r = _vpair_rng(16); c3 = (int(r.integers(1, 4)), -int(r.integers(1, 3)), 0)
    def shift(w, c):
        d = {}
        for R, H, n in zip(w.r_vectors, w.h_r_meV, w.ndegen):
            for a in (0, 1):
                for b in (0, 1): d.setdefault(tuple(np.array(R)+np.array(c)*(b-a)), np.zeros((2, 2), complex))[a, b] += H[a, b]/n
        Rs = sorted(d); return eq.WannierTightBinding(2, np.array(Rs), np.ones(len(Rs), int), np.array([d[x] for x in Rs]), [0, 1], ["a", "b"])
    for tz, n, U, lo, hi in ((.9, 1.7, 1.8, .7, 1.), (.4, 1.75, 1.5, 0., .3)):
        w = fp.layered_stack_wannier(n_layers=2, t=1., t_prime=-.2, t_perp=tz); x = []
        for c in ((0, 0, 0), (1, 0, 0), c3): z = fp.run_fluctuation_pairing(shift(w, c), kernel=fp.hubbard_kernel([0, 1], U), kT=.1, density=n, nk=24, nk_fs=16, energy_unit="t"); L = z.leading; x.append((float(L["eigenvalues"][0]), float(L["inter_site_pair_weight"]), any("unit cell" in str(v) for v in z.certificate.warnings)))
        ok &= lo <= x[0][1] <= hi and not x[0][2] and all(a[2] or abs(a[1]-x[0][1]) < .03 for a in x); out.append(f"t_perp={tz}, second layer in cell (0,0), (1,0), {c3[:2]}: eigenvalue " + ", ".join(f"{a[0]:.5f}" for a in x) + "; weight " + ", ".join(f"{a[1]:.3f}{' with a warning' if a[2] else ''}" for a in x))
    return ok, "; ".join(out)

@check("V16-145", "symmetry: every odd-parity state of a square lattice belongs to the two-dimensional E_u, so triplet eigenvalues come in equal pairs at every size; and a kernel on a circle, "
       "g(m) sum_l c_l cos l(a - b), whose eigenvalues are c_l N/2 times those of a small frequency matrix (own diagonalisation), each twice")
def _():
    import numpy as np
    from equipoise import fluctuation_pairing as fp, fluctuation_eliashberg as fe
    r = _vpair_rng(9); out = []; ok = True
    for tp, n, kT, U, M in ((-.1, .55, .09, 1.8, 16), (-.25, .7, .07, 1.5, 16), (-.1, .55, .09, 1.8, 8)):
        a = fe.run_linearized_eliashberg(fp.normal_state(fp.layered_stack_wannier(n_layers=1, t=1., t_prime=tp), nk=24, kT=kT, density=n), fp.hubbard_kernel([0], U), channel="triplet", n_matsubara=M, solve_comparison_variants=False)
        e = np.array(a["eigenvalues"]); ok &= bool(abs(e[1]-e[0]) < 1e-3*e[0] and abs(e[3]-e[2]) < 1e-3*e[0]); out.append(f"t'={tp} n={n}, {a['solver']['dimension']} unknowns: {np.array2string(e, precision=6)}")
    for nf, M, c, al in ((120, 12, {1: 1., 3: r.uniform(.5, .7)}, 0.), (int(r.integers(140, 200)), 10, {1: 1.}, .4), (40, 8, {1: 1., 3: .6}, .4), (400, 12, {1: 1., 3: .6}, .3)):
        t = 2*np.pi*np.arange(nf)/nf; g = 1/(1+(al*np.arange(2*M))**2); kT = .05; k = np.arange(M); om = (2*k+1)*np.pi*kT
        G = -sum(x*np.cos(l*(t[:, None]-t[None])) for l, x in c.items()); F = np.linalg.eigvalsh(np.pi*kT*(g[abs(k[:, None]-k[None])]+g[k[:, None]+k[None]+1])/np.sqrt(om[:, None]*om[None]))
        ex = np.sort(np.repeat([x/2*f for x in c.values() for f in F], 2))[::-1][:4]; e = fe.solve_linearized_eliashberg(np.full(nf, 1/nf), g[:, None, None]*G, kT=kT, n_matsubara=M, n_eig=4)[0].eigenvalues
        ok &= bool(len(e) == 4 and np.all(abs(e-ex) < 1e-3*ex[0])); out.append(f"circle, {nf*M} unknowns: {np.round(e, 4).tolist()} (exact {np.round(ex, 4).tolist()})")
    return ok, "; ".join(out)

@check("V16-146", "own Lindhard function: share of the frequency-dependent vertex V(i Omega) - U on the Fermi contour that is left at the highest boson frequency used; above 25 % the result must carry the "
       "documented cutoff warning (more than 20 % left) or a pairing_tail_fraction above 0.2; less than 10 % left as control (no warning)")
def _():
    import numpy as np
    from equipoise import fluctuation_pairing as fp, fluctuation_eliashberg as fe
    out = []; ok = True
    for tp, n, kT, U, M, nk in ((0., .88, .012, 1.25, 6, 32), (0., .88, .02, 1.2, 3, 32), (-.1, round(_vpair_rng(19).uniform(.88, .92), 3), .03, 1.1, 2, 24), (-.1, .85, .15, 1.5, 32, 24)):
        mu, C = _vpair_chi0(nk, kT, n, tp, (0., 2*np.pi*kT*(2*M-1))); k = _vpair_orbit(mu, tp, 80)[0]; V = 1.5*U*U*C/(1-U*C)-.5*U*U*C/(1+U*C); v = [np.abs(_vpair_bil(x, k[:, None]-k[None])).max() for x in V]; own = v[1]/v[0]
        a = fe.run_linearized_eliashberg(fp.normal_state(fp.layered_stack_wannier(n_layers=1, t=1., t_prime=tp), nk=nk, kT=kT, density=n), fp.hubbard_kernel([0], U), n_matsubara=M, n_eig=1, solve_comparison_variants=False)
        f = a["solver"]["pairing_tail_fraction"]; told = any("cutoff" in str(x) for x in a["warnings"]) or (f is not None and f > .2); ok &= told if own > .25 else not told if own < .1 else True
        out.append(f"n={n} kT={kT}, {M} frequencies: {own:.0%} left; pairing_tail_fraction {f}, cutoff warning {any('cutoff' in str(x) for x in a['warnings'])}")
    return ok, "; ".join(out)

@check("V16-147", "closed formula of the two-site Hubbard model, E = U/2 - sqrt(U^2/4+4t^2) against -4t^2/U, error 8 t^4/U^3 per site, and own exact diagonalisation of larger clusters: at half filling the t-J limit is right with an "
       "error of higher order than promised, so hubbard_to_tj must certify it; without the three-site term the asymptotic test must pass (error of order 1); wrong J (factor 0.9 or 1.1) as negative control")
def _():
    import numpy as np, equipoise as eq, equipoise.tj_model as tj
    r = _vpair_rng(23); out = []; ok = True; keep = tj.TJLatticeModel; tz = round(r.uniform(.4, .9), 2)
    for nm, k, f in (("2 sites", dict(lx=2, ly=1, n_layers=1, n_holes=0), 1.), ("4 sites", dict(lx=4, ly=1, n_layers=1, n_holes=0), 1.), ("2 x 2", dict(lx=2, ly=2, n_layers=1, n_holes=0), 1.), (f"2 x 1 x 2, t_perp={tz}", dict(lx=2, ly=1, n_layers=2, n_holes=0, J_perp_bare=0., t_perp=tz), 1.),
            ("5 sites, 1 hole", dict(lx=5, ly=1, n_layers=1, n_holes=1), 1.), ("default, no three-site term", dict(include_three_site=False), 1.), ("4 sites, J x 0.9", dict(lx=4, ly=1, n_layers=1, n_holes=0), .9), ("default, J x 1.1", {}, 1.1)):
        try:
            tj.TJLatticeModel = lambda *a, **q: keep(*a, **{**q, "J": f*q["J"]}); c = eq.EffectiveModel.hubbard_to_tj(**k).certify_limit()
        finally: tj.TJLatticeModel = keep
        if f != 1. and abs(eq.EffectiveModel.hubbard_to_tj(**k).certify_limit().operating_point.effective_energy-c.operating_point.effective_energy) < 1e-6: out.append(f"{nm}: J could not be changed from outside, control left out"); continue
        x = c.passed_asymptotic_convergence if "no three" in nm else c.verdict == "certified_within_tol"; e = [p.energy_abs_error for p in c.asymptotic_points]; ok &= bool(x) == (f == 1.)
        if f == 1. and k.get("n_holes") == 0:       # the parent energy is right and its distance from the t-J energy falls with the third power of 1/U
            T = _vpair_layers(k["lx"], k["ly"], k["n_layers"], tz=k.get("t_perp", 0.))[0]; N = len(T); o = _vpair_hub(N, N//2, N//2, T, 96.)[0]/N; ok &= abs(o-c.asymptotic_points[-1].parent_energy_shifted) < 1e-7 and 7. < e[-2]/e[-1] < 9.
        out.append(f"{nm}: {c.verdict}, asymptotic test {c.passed_asymptotic_convergence}, energy errors {', '.join('%.1e' % v for v in e)}")
    return ok, "; ".join(out)

@check("V16-148", "own exact diagonalisation of the Hubbard cluster, mean of S.S over all nearest-neighbour bonds along x and y: the parent value which hubbard_to_tj compares with the t-J mean; "
       "3 x 2 and 2 x 3 clusters, one of them with a ground state of total spin 1; 2 x 2 (all bonds equal) and chains as controls")
def _():
    import numpy as np, equipoise as eq
    out = []; ok = True; U = float(round(_vpair_rng(24).uniform(30., 60.)))
    for lx, ly, nh, tp in ((3, 2, 0, 0.), (2, 3, 2, 0.), (3, 2, 2, 0.), (3, 2, 2, -.3), (2, 2, 0, 0.), (5, 1, 1, 0.)):
        N = lx*ly; T, bx, by, _r = _vpair_layers(lx, ly, 1, tp=tp); n = N-nh; S = _vpair_hub(N, (n+1)//2, n//2, T, U)[2]["SS"]; own = np.mean([S(i, j) for i, j in bx+by])
        p = eq.EffectiveModel.hubbard_to_tj(lx=lx, ly=ly, n_layers=1, n_holes=nh, t_prime=tp).evaluate_point(U); v = [x for k, x in p.observable_residuals.items() if "spin" in k]; ok &= bool(v) and all(abs(x["parent"]-own) < 2e-3 and abs(x["effective"]-own) < .01 for x in v)
        out.append(f"{lx} x {ly}, {nh} holes{', t_prime=%g' % tp if tp else ''}: parent {', '.join('%.4f' % x['parent'] for x in v)}, t-J {', '.join('%.4f' % x['effective'] for x in v)} (own Hubbard {own:.4f})")
    return ok, f"U={U:g}: " + "; ".join(out)

@check("V16-149", "a kernel for one orbital cannot describe a two-orbital model: run_linearized_eliashberg, run_flex and find_pairing_instability_temperature must refuse it (as run_fluctuation_pairing does), and "
       "hubbard_kernel must refuse a list of U with a surplus entry; the matching kernel as control, U = 2 given as a NumPy integer is U = 2")
def _():
    import numpy as np
    from equipoise import fluctuation_pairing as fp, fluctuation_eliashberg as fe, fluctuation_instability as fi
    from equipoise.fluctuation_flex import run_flex
    out = []; ok = True; w = fp.layered_stack_wannier(n_layers=2, t=1., t_prime=-.2, t_perp=.5); w3 = fp.layered_stack_wannier(n_layers=3, t=1., t_perp=.4)
    F = {"Eliashberg": lambda w, k, n: fe.run_linearized_eliashberg(fp.normal_state(w, nk=12, kT=.12, density=n), k, n_matsubara=6, nk_fs=12, solve_comparison_variants=False)["eigenvalues"][0],
         "FLEX alpha_S": lambda w, k, n: run_flex(w, k, nk=(8, 8), kT=.2, density=n, n_freq=24, max_iter=15).alpha_spin,
         "search": lambda w, k, n: fi.find_pairing_instability_temperature(w, k, kT_min=.1, kT_max=.3, density=n, nk=10, nk_fs=10, target_eigenvalue=.12, n_coarse_steps=2, max_root_evals=2, omega_cutoff=12.).status}
    for nm, f in F.items():
        a = _vpair_try(lambda: f(w, fp.hubbard_kernel([0, 1], 1.7), 1.8)); ok &= a[0] is not None and a[0] == a[0]
        for lab, ww, k, n in (("one orbital for two", w, fp.hubbard_kernel([0], 1.7), 1.8), ("two orbitals for three", w3, fp.hubbard_kernel([0, 1], 1.7), 2.7)):
            b = _vpair_try(lambda: f(ww, k, n)); ok &= b[0] is None; out.append(f"{nm}, {lab}: {b[1] or b[0]}")
        out.append(f"matching kernel: {a[0]}")
    b = _vpair_try(lambda: fp.hubbard_kernel([0, 1], [1., 1., 5.])); ok &= b[0] is None; out.append(f"three U for two sites: {'accepted' if b[1] is None else 'refused'}")
    try: k = np.array(fp.hubbard_kernel([0, 1], np.int64(2)).u_spin); x = np.allclose(k, np.array(fp.hubbard_kernel([0, 1], 2.).u_spin))
    except TypeError as e: x = f"TypeError {str(e)[:50]}"
    ok &= x is True; return ok, "; ".join(out) + f"; U = np.int64(2) equals U = 2.0: {x}"

@check("V16-150", "variational principle, own Hartree-Fock free energy (same mesh, uniform moment with the sign pattern of the seed): a result with converged=True may not lie above it "
       "(warning or converged=False ok for the double stripes); a simple stripe and the Neel state as controls (converged, no warning)")
def _():
    import numpy as np
    from equipoise import fluctuation_pairing as fp, broken_symmetry_rpa as b
    def own(s, tp, U, n, kT, nk=12):
        L1, L2 = s.shape; N = s.size; k = 2*np.pi*np.arange(nk)/nk; K = [x.ravel() for x in np.meshgrid(k, k, indexing="ij")]; H = np.zeros((nk*nk, N, N), complex)
        for x in range(L1):
            for y in range(L2):
                for dx, dy, t in [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1)]+[(a, c, tp) for a in (1, -1) for c in (1, -1)]: X, Y = x+dx, y+dy; H[:, x*L2+y, X % L1*L2+Y % L2] -= t*np.exp(1j*(K[0]*(X//L1)+K[1]*(Y//L2)))
        def F(m):
            E = np.linalg.eigvalsh(H-np.diag(U*m/2*s.ravel())).ravel(); lo, hi = E.min()-3, E.max()+3
            for _ in range(60): mu = (lo+hi)/2; lo, hi = (mu, hi) if np.sum(1-np.tanh((E-mu)/2/kT)) < n*E.size else (lo, mu)
            return -2*kT*np.sum(np.logaddexp(0, -(E-mu)/kT))/E.size+mu*n+U*(n*n+m*m)/4
        g = np.linspace(0, min(n, 2-n), 25); f = [F(m) for m in g]; i = int(np.argmin(f)); g = np.linspace(g[max(i-1, 0)], g[min(i+1, 24)], 13); f2 = [F(m) for m in g]; return g[int(np.argmin(f2))], min(f2)
    out = []; ok = True; P = dict(double_stripe=(4, 1, np.array([[1.], [1], [-1], [-1]])), stripe_x=(2, 1, np.array([[1.], [-1]])), neel=(2, 2, np.array([[1., -1], [-1, 1]])))
    for pat, tp, U, n in (("double_stripe", 0., 6., .75), ("double_stripe", 0., round(_vpair_rng(21).uniform(5., 7.), 2), .75), ("double_stripe", -.2, 4.5, 1.), ("stripe_x", 0., 6., .8), ("neel", -.1, 6., 1.)):
        l1, l2, s = P[pat]; m, f = own(s, tp, U, n, .05); z, why, w = _vpair_try(lambda: b.run_sdw_hartree_fock(fp.layered_stack_wannier(n_layers=1, t=1., t_prime=tp), fp.hubbard_kernel([0], U), supercell=(l1, l2, 1), pattern=pat, kT=.05, density=n, nk_super=12))
        d = z.free_energy_per_prim_cell-f; told = len(w) > 0 or not z.converged; ok &= d < 3e-4 and not told if pat in ("neel", "stripe_x") else d < 3e-4 or told; out.append(f"{pat} t'={tp} U={U} n={n}: moment {z.max_site_moment_muB:.3f}, energy too high by {d:+.5f}, converged={z.converged} (own moment {m:.3f})")
    return ok, "; ".join(out)

@check("V16-151", "own diagonalisation of a dimer with g = 3.5 or another g, and the closed RPA formula: change of the uniform susceptibility by the coupling between the dimers, when only the solver (sectors, or run_ftlm_thermodynamics) is told the g factor "
       "(refusal, or a warning that names the g factor or g_tensor ok); the same call with matching g and a g = 2 dimer as controls (no such message)")
def _():
    import numpy as np, equipoise as eq
    out = []; ok = True; T = np.array([25., 10.]); g1 = round(_vpair_rng(26).uniform(2.8, 4.5), 1)
    for g, give, J, Jp in ((2., False, 1.5, .4), (3.5, True, 1.5, .4), (3.5, False, 1.5, .4), (g1, False, 1.1, .3), (3.5, True, 1.4, .4), (3.5, False, 1.4, .4)):
        ft = J == 1.4; c = eq.run_ftlm_thermodynamics(_vpair_spec(J=J), T, energy_unit="meV", g_tensor=g*np.eye(3)) if ft else _vpair_sect(T, g=g, J=J)
        z, why, w = _vpair_try(lambda: eq.cluster_perturbation_susceptibility(c, [([2.], Jp), ([-2.], Jp)], q_vectors=[[0.]], strict=False, **(dict(g_tensor=g) if give else {})))
        own = []
        for t in T: X = _vpair_chi(2, [(0, 1, J)], t, 2, 0., g); own.append(_vpair_rpa(X, 0., [(1, 0, 2., Jp)], g=g)[0]/(X.sum()/2)-1)
        if z is None: ok &= g != 2. and not give; out.append(f"{'FTLM' if ft else 'sector solver'} g={g}: {why}"); continue
        told = any(k in str(m) for m in [y.message for y in w]+list(z.warnings) for k in ("g_tensor", "g tensor", "g factor", "g-factor", "g =", "g=")); x = [float(z.chi_cpt_emu_per_mol[i, 0, 2, 2]/z.chi_bare_emu_per_mol[i, 0, 2, 2]-1) for i in (0, 1)]
        good = max(abs(a-c) for a, c in zip(x, own)) < .004; ok &= good and not told if give or g == 2. else good or told; out.append(f"{'FTLM' if ft else 'sector solver'} g={g}, dressing {'the same g' if give else 'default'}: {100*x[0]:.2f} % and {100*x[1]:.2f} % (exact {100*own[0]:.2f} and {100*own[1]:.2f}){' with a message' if told else ''}")
    return ok, "; ".join(out)

@check("V16-152", "definition of the option: omega_cutoff is the energy up to which the frequencies are kept, so the cutoff at every temperature of find_pairing_instability_temperature must be the requested one within two "
       "steps of 2 pi kT (refusal, or a warning that names the cutoff or n_freq ok); a cutoff of 30 as control (no such warning)")
def _():
    import numpy as np
    out = []; ok = True
    for c in (10., round(_vpair_rng(28).uniform(3., 8.), 1), 30.):
        z, why, wr = _vpair_search(omega_cutoff=c); told = z is None or any("cutoff" in str(x).lower() or "n_freq" in str(x) for x in [y.message for y in wr]+list(z.warnings)); pts = [] if z is None else [(round(p.kT, 3), round(p.omega_cutoff, 1)) for p in z.points]
        bad = [p for p in pts if not c-.1 <= p[1] <= c+4*np.pi*p[0]+.1]; ok &= told or not bad if c < 30. else bool(pts) and not bad and not told; out.append(f"omega_cutoff={c:g}: used (kT, cutoff) {pts}{' with a message' if told else ''}")
    return ok, "; ".join(out)

@check("V16-153", "own statement of convergence: an eigenvalue solver stopped after one or three steps has not converged (residual 25 times the eigenvalue), so find_pairing_instability_temperature may not report converged=True at every temperature together with "
       "another verdict than the converged solver (refusal or warning ok); 40 steps (default) and 200 steps as controls, the latter with converged=True everywhere and no such warning")
def _():
    out = []; ok = True
    for U, tg, few in ((1.5, .25, 3), (1.3, round(_vpair_rng(31).uniform(.13, .17), 3), 1)):
        r = {n: _vpair_search(U, target_eigenvalue=tg, omega_cutoff=16., **k)[0] for n, k in (("default", {}), ("200 steps", dict(gap_max_iter=200, gap_tol=1e-9)), (f"{few} step(s)", dict(gap_max_iter=few)))}; a, b, c = r.values()
        ok &= a.status == b.status == "instability_found" and abs(a.approximation_instability_kT/b.approximation_instability_kT-1) < .02 and all(p.converged for p in b.points) and not any("converge" in str(x).lower() for x in b.warnings) and (c is None or c.status == a.status or not all(p.converged for p in c.points) or any("converge" in str(x).lower() for x in c.warnings))
        out.append(f"U={U}, target {tg}: " + "; ".join(f"{n} {z.status}, converged {[p.converged for p in z.points]}" if z else f"{n} refused" for n, z in r.items()))
    return ok, "; ".join(out)

@check("V16-154", "definition: a grid point whose own certificate fails, or whose largest eigenvalue is zero to rounding, has no leading channel, so pairing_sensitivity_map may not give it the status 'ok' or "
       "count it; almost empty and almost full bands on a coarse mesh; two ordinary fillings on a finer mesh as control (status 'ok', counted)")
def _():
    from equipoise import fluctuation_pairing as fp
    out = []; ok = True; w = fp.layered_stack_wannier(n_layers=1, t=1., t_prime=-.1); r = _vpair_rng(17); d0 = round(r.uniform(1.976, 1.986), 4)
    for d in ([.012, .014, .8], [d0, 1.99, .8]):
        z = fp.pairing_sensitivity_map(lambda density: dict(wtb=w, kernel=fp.hubbard_kernel([0], 1.), density=density), {"density": d}, modes=("fixed_interaction",), kT=.08, nk=16, nk_fs=12)
        bad = [p for p in z["points"] if p["status"] == "ok" and not (p["certificate_passed"] and p["lambda_1"] > 1e-10)]; b = z["robustness"]["fixed_interaction"]; ok &= not bad and b["n_ok"] == sum(p["status"] == "ok" for p in z["points"]) == sum(b["leading_counts"].values())
        out.append(f"densities {d}: status {[p['status'] for p in z['points']]}, certificate {[p.get('certificate_passed') for p in z['points']]}, eigenvalue {[float('%.1e' % p.get('lambda_1', 0)) for p in z['points']]}, n_ok {b['n_ok']}, counts {b['leading_counts']}")
    z = fp.pairing_sensitivity_map(lambda density: dict(wtb=fp.layered_stack_wannier(n_layers=1, t=1., t_prime=-.18), kernel=fp.hubbard_kernel([0], 1.6), density=density), {"density": [1.1, 1.15]}, modes=("fixed_interaction",), kT=.08, nk=48, nk_fs=24)
    b = z["robustness"]["fixed_interaction"]; ok &= [p["status"] for p in z["points"]] == ["ok"]*2 and b["n_ok"] == 2 and b["leading_counts"] == {"B1g": 2}; out.append(f"densities 1.1, 1.15: status {[p['status'] for p in z['points']]}, n_ok {b['n_ok']}, counts {b['leading_counts']}")
    return ok, "; ".join(out)

@check("V16-155", "definition of the Neel state: both the neighbour along x and the one along y have the opposite moment; read from the returned site moments with the periodic repetition of the cell, the label 'neel' "
       "may not be given otherwise (refusal ok); the 2 x 2 cell, a stripe, and a chain without hopping along y in the 2 x 1 cell (there the label is right) as controls")
def _():
    import numpy as np, equipoise as eq
    from equipoise import fluctuation_pairing as fp, broken_symmetry_rpa as b
    out = []; ok = True; w = fp.layered_stack_wannier(n_layers=1, t=1., t_prime=-.1)
    wc = eq.WannierTightBinding(1, np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]]), np.ones(3, int), np.array([[[0.]], [[-1.]], [[-1.]]]), [0], ["a"])
    for pat, sc, U in (("neel chain", (2, 1, 1), 8.), ("neel", (2, 1, 1), 8.), ("neel", (1, 2, 1), 6.), ("neel", (3, 2, 1), 8.), ("neel", (2, 2, 1), 8.), ("stripe_x", (2, 1, 1), 8.)):
        chain = "chain" in pat; z, why, _w = _vpair_try(lambda: b.run_sdw_hartree_fock(wc if chain else w, fp.hubbard_kernel([0], U), supercell=sc, pattern=pat.split()[0], kT=.05, density=1., nk_super=6))
        if z is None: ok &= sc not in ((2, 2, 1),) and pat == "neel"; out.append(f"{pat} in {sc}: refused"); continue
        m = np.array(z.site_moments_muB); c = np.array(z.supercell_model.cell_offsets)[:, :2]; M = np.zeros(sc[:2]); M[c[:, 0], c[:, 1]] = m; mx = abs(M).max(); true = mx > .05 and all(np.max(abs(M+np.roll(M, 1, a))) < .05*mx for a in ((0,) if chain else (0, 1)))
        ok &= (z.pattern == "neel") == bool(true); out.append(f"{pat} in {sc}: label {z.pattern}, moments {np.round(M, 2).tolist()}, Neel state {bool(true)}")
    return ok, "; ".join(out)

@check("V16-156", "units: the same model with all energies multiplied by 0.001 (eV instead of meV) or by 80 is the same model, so the certificate of pam_to_kondo_lattice must have the same errors and the same verdict; "
       "softcore_to_hardcore_boson as control")
def _():
    import equipoise as eq
    E = eq.EffectiveModel; out = []; ok = True; J = round(_vpair_rng(25).uniform(1.2, 2.), 2)
    for L, jk, U in ((3, 1., 24.), (4, 1.6, 48.), (3, J, 48.)):
        c = [E.pam_to_kondo_lattice(n_sites=L, t=s, J_K_target=jk*s, U_f_operating=U*s, U_f_sequence=[u*s for u in (6., 12., 24., 48., 96.)]).certify_limit() for s in (1., 1e-3, 80.)[:3 if L*jk == 3 else 2]]; e = [x.operating_point.max_observable_rel_error for x in c]
        ok &= all(abs(x-e[0]) < .01*e[0] for x in e) and len({x.verdict for x in c}) == 1; out.append(f"Kondo, {L} cells, J_K={jk}: largest error {' against '.join('%.4f' % x for x in e)}, {' against '.join(x.verdict for x in c)}")
    c = [E.softcore_to_hardcore_boson(t=s, V=.5*s, U_operating=32*s, U_sequence=[u*s for u in (4., 8., 16., 32., 64.)]).certify_limit() for s in (1., 1e-3)]; e = [x.operating_point.max_observable_rel_error for x in c]
    ok &= abs(e[0]-e[1]) < .01*e[0] and c[0].verdict == c[1].verdict; return ok, "; ".join(out) + f"; bosons: {e[0]:.4f} against {e[1]:.4f}"

@check("V16-157", "definition: the static RPA eigenvalue belongs to the boson frequency 0; a window of matsubara_bare_susceptibility that starts at m_start > 0 does not contain it, so matsubara_rpa must refuse it or say so "
       "(refusal or warning ok); the full window, checked with an own Lindhard function, as control")
def _():
    import numpy as np
    from equipoise import fluctuation_pairing as fp, fluctuation_dynamic as fd
    out = []; ok = True; r = _vpair_rng(27)
    for tp, n, U, m in ((-.2, .8, 1.6, 2), (0., round(r.uniform(.8, .95), 2), 1.2, 1)):
        ns = fp.normal_state(fp.layered_stack_wannier(n_layers=1, t=1., t_prime=tp), nk=10, kT=.2, density=n); own = U*float(_vpair_chi0(10, .2, n, tp, (0.,))[1].max())
        for kw in ({}, dict(m_start=m)):
            z, why, w = _vpair_try(lambda: fd.matsubara_rpa(fd.matsubara_bare_susceptibility(ns, n_matsubara=12, **kw), fp.hubbard_kernel([0], U))); a = None if z is None else float(z["alpha_spin"] if isinstance(z, dict) else z.alpha_spin)
            good = a is not None and abs(a-own) < .01*own; ok &= good or z is None or len(w) > 0 if kw else good and not w; out.append(f"U={U}, first frequency {kw.get('m_start', 0)}: alpha_spin {why or round(a, 4)} (own {own:.4f})")
    return ok, "; ".join(out)

@check("V16-158", "the order of the power law does not depend on the order in which the values of U are listed: compare_hubbard_and_tj_strong_coupling with a list (order 2, the t-J limit with the three-site term) and with the same list rearranged (refusal or warning ok for the rearranged one, no warning for the first)")
def _():
    import equipoise as eq
    out = []; ok = True; U = [32., 64., 128., 256.]; r = _vpair_rng(30); p = [U[i] for i in r.permutation(4)]
    for k in (dict(lx=2, ly=1, n_layers=2, n_holes=2, compute_pair_binding=False), dict(lx=4, ly=1, n_layers=1, n_holes=1, compute_pair_binding=False)):
        a, _why, wa = _vpair_try(lambda: eq.compare_hubbard_and_tj_strong_coupling(U_sequence=U, **k)["energy_order"]); ok &= abs(a-2) < .1 and not wa
        for q in (U[::-1], p):
            z, why, w = _vpair_try(lambda: eq.compare_hubbard_and_tj_strong_coupling(U_sequence=q, **k)["energy_order"]); ok &= z is None or abs(z-a) < 1e-6 or len(w) > 0; out.append(f"{k['lx']} x {k['ly']} x {k['n_layers']}, U={[int(x) for x in q]}: {why or round(z, 4)} (ascending {a:.4f})")
    return ok, "; ".join(out)

# ==================== V16-159 to V16-189: vapour and melt growth, containers, Wannier import, cluster expansion, part of the SSE checks

def _vmatrng(k):
    import numpy as np
    return np.random.default_rng([int(os.environ.get("AUDIT_SEED", "16")), k])

def _vmatask(f):
    """(result or None, text of the refusal, list of the warnings that were raised or stored in the result)"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: r, why = f(), ""
        except (ValueError, NotImplementedError) as e: r, why = None, f"{type(e).__name__} ({str(e)[:70]})"
    t = [str(x.message) for x in w if issubclass(x.category, (UserWarning, RuntimeWarning))]
    for n in ("warnings", "guardrail_warnings"):
        x = r.get(n) if isinstance(r, dict) else getattr(r, n, None); t += [str(q) for q in ([x] if isinstance(x, str) and x else x or [])]
    for n in ("audit", "causality_audit"):
        x = getattr(r, n, None); t += [str(q) for q in (x.get("warnings") or [])] if isinstance(x, dict) else []
    return r, why, t

# enthalpy (kJ/mol) and entropy (J/mol K) at 298 K; any numbers would do, because each input below is built from its own exact answer
_VMATD = {"Ar": ({"Ar": 1}, 0., 154.8), "N2": ({"N": 2}, 0., 191.6), "H2": ({"H": 2}, 0., 130.7), "O2": ({"O": 2}, 0., 205.1), "NH3": ({"N": 1, "H": 3}, -45.9, 192.8), "Mg": ({"Mg": 1}, 147.1, 148.6), "Zn": ({"Zn": 1}, 130.4, 161.),
          "Al": ({"Al": 1}, 330., 164.6), "AlO": ({"Al": 1, "O": 1}, 67., 218.4), "Ga": ({"Ga": 1}, 272., 169.1), "In": ({"In": 1}, 243., 173.8), "As2": ({"As": 2}, 222.2, 239.4), "As4": ({"As": 4}, 143.9, 314.), "Cd": ({"Cd": 1}, 111.8, 167.7),
          "Se2": ({"Se": 2}, 146., 252.), "Ca": ({"Ca": 1}, 177.8, 154.9), "Sr": ({"Sr": 1}, 164.4, 164.6), "Ti": ({"Ti": 1}, 473., 180.3), "TiO": ({"Ti": 1, "O": 1}, 54.4, 233.5), "Hf": ({"Hf": 1}, 619.2, 186.9), "HfO": ({"Hf": 1, "O": 1}, 50.2, 234.),
          "Si": ({"Si": 1}, 450., 168.), "SiO": ({"Si": 1, "O": 1}, -99.6, 211.6), "MgO(s)": ({"Mg": 1, "O": 1}, -601.6, 27.), "ZnO(s)": ({"Zn": 1, "O": 1}, -350.5, 43.7), "AlN(s)": ({"Al": 1, "N": 1}, -318., 20.2), "GaN(s)": ({"Ga": 1, "N": 1}, -156.8, 36.5),
          "GaAs(s)": ({"Ga": 1, "As": 1}, -71., 64.2), "InAs(s)": ({"In": 1, "As": 1}, -58.6, 75.7), "ZnSe(s)": ({"Zn": 1, "Se": 1}, -163., 84.), "CdSe(s)": ({"Cd": 1, "Se": 1}, -136., 96.), "CaO(s)": ({"Ca": 1, "O": 1}, -635.1, 38.1),
          "SrO(s)": ({"Sr": 1, "O": 1}, -592., 57.2), "Al2O3(s)": ({"Al": 2, "O": 3}, -1675.7, 50.9), "MgAl2O4(s)": ({"Mg": 1, "Al": 2, "O": 4}, -2299.1, 88.7), "TiO2(s)": ({"Ti": 1, "O": 2}, -944., 50.6), "SrTiO3(s)": ({"Sr": 1, "Ti": 1, "O": 3}, -1672.4, 108.8),
          "HfO2(s)": ({"Hf": 1, "O": 2}, -1144.7, 59.3), "SiO2(s)": ({"Si": 1, "O": 2}, -910.7, 41.5), "HfSiO4(s)": ({"Hf": 1, "Si": 1, "O": 4}, -2065., 95.)}

def _vmatg(n, T, off={}): return (_VMATD[n][1] - T*_VMATD[n][2]/1e3)/96.48533212 + sum(x*off.get(e, 0.) for e, x in _VMATD[n][0].items())   # eV; off = shift of the energy zero of each element

def _vmatmake(T, P, gas, free, phases):
    """Own exact equilibrium: the partial pressures `free` fix the potentials of the non-metals, dG = 0 of the phases (amount, solid) or (amount, {end member: y}, omega) those of
    the metals; 1 mol of gas. Returns the feed (mol of each element) and the potentials (eV). The minimum of a convex problem is unique, so this is the answer for that feed."""
    import numpy as np
    k = KB*T; lam = {}; rows = []; c = lambda n: _VMATD[n][0]
    for s, p in free.items():
        e, = [e for e in c(s) if e not in lam]; lam[e] = (_vmatg(s, T) + k*math.log(p) - sum(lam[f]*x for f, x in c(s).items() if f in lam))/c(s)[e]
    for ph in phases: rows += [(ph[1], _vmatg(ph[1], T))] if isinstance(ph[1], str) else [(n, _vmatg(n, T) + k*math.log(y) + ph[2]*(1-y)**2) for n, y in ph[1].items()]
    new = sorted({e for n, _ in rows for e in c(n)} - set(lam)); A = np.array([[c(n).get(e, 0.) for e in new] for n, _ in rows], float); b = np.array([g - sum(lam[e]*x for e, x in c(n).items() if e in lam) for n, g in rows])
    x = np.linalg.lstsq(A, b, rcond=1e-12)[0]; assert abs(A@x - b).max() < 1e-9; lam.update(zip(new, map(float, x)))
    p = {s: math.exp((sum(lam[e]*x for e, x in c(s).items()) - _vmatg(s, T))/k) for s in gas if s != "Ar"}; p["Ar"] = P - sum(p.values()); assert p["Ar"] > .1*P; feed = {}
    lam["Ar"] = _vmatg("Ar", T) + k*math.log(p["Ar"])
    for n, w in [(s, v/P) for s, v in p.items()] + [(n, ph[0]*y) for ph in phases for n, y in ([(ph[1], 1.)] if isinstance(ph[1], str) else ph[1].items())]:
        for e, x in c(n).items(): feed[e] = feed.get(e, 0.) + w*x
    return feed, lam

def _vmatcvd(T, P, gas, solids, feed, off={}):
    """package result; solids are names or (end member a, end member b, omega) for the alloy 'ss' """
    from equipoise import vapor_growth as v, melt_growth as m
    c = lambda n: {e: float(x) for e, x in _VMATD[n][0].items()}; S = []
    for s in solids:
        if isinstance(s, str): S.append(m.SolidPhaseSpec(s, c(s), gibbs_fn=lambda T, s=s: _vmatg(s, T, off))); continue
        A, = set(c(s[0])) - set(c(s[1])); B, = set(c(s[1])) - set(c(s[0])); X, = set(c(s[0])) & set(c(s[1]))
        S.append(m.SolidSolutionPhaseSpec("ss", m.SublatticePartitionSpec("s", 1., (A, B), {A: A, B: B}, {A: _vmatg(s[0], T, off), B: _vmatg(s[1], T, off)}, {(A, B): s[2]} if s[2] else {}), {X: 1.}))
    r = v.evaluate_cvd_deposition_point(v.IdealGasMixtureModel([v.GasSpeciesSpec(n, c(n), standard_gibbs_fn=lambda T, n=n: _vmatg(n, T, off)) for n in gas]), S, feed, T, P, feed_mode="elements")
    return r, {k: float(x) for k, x in r.deposited_solid_moles.items()}, next((B for s in solids if not isinstance(s, str) for B in set(c(s[1])) - set(c(s[0]))), None)

_VMATALLOY = {"(Mg,Zn)O": ("MgO(s)", "ZnO(s)", ["Ar", "O2", "Mg", "Zn"], lambda P: {"O2": .04*P}), "(Al,Ga)N": ("AlN(s)", "GaN(s)", ["Ar", "H2", "NH3", "Al", "Ga"], lambda P: {"H2": .4*P, "NH3": .1*P}), "(Ga,In)As": ("GaAs(s)", "InAs(s)", ["Ar", "Ga", "In", "As2", "As4"], lambda P: {"As4": 5e-4*P}),
              "(Zn,Cd)Se": ("ZnSe(s)", "CdSe(s)", ["Ar", "Zn", "Cd", "Se2"], lambda P: {"Se2": 1.5e-3*P}), "(Ca,Sr)O": ("CaO(s)", "SrO(s)", ["Ar", "O2", "Ca", "Sr"], lambda P: {"O2": .01*P})}

def _vmatpool(L, S=True):
    from equipoise import solid_state_synthesis as s
    return [s.SynthesisPhaseSpec(n, k, h/96.48533212, entropy_eV_per_fu_K=(e/96485.33212 if (S is True or n in (S or ())) else 0.)) for n, k, h, e in L]

_VMATOX = {"BaO": ({"Ba": 1, "O": 1}, -548., 72.1), "BaAl2O4": ({"Ba": 1, "Al": 2, "O": 4}, -2325.5, 148.), "SrO": ({"Sr": 1, "O": 1}, -592., 57.2), "SrAl2O4": ({"Sr": 1, "Al": 2, "O": 4}, -2338., 108.8), "Li2O": ({"Li": 2, "O": 1}, -597.9, 37.6), "Li2SiO3": ({"Li": 2, "Si": 1, "O": 3}, -1648.1, 79.8),
           "CoO": ({"Co": 1, "O": 1}, -237.9, 53.), "Co3O4": ({"Co": 3, "O": 4}, -891., 102.5), "MnO": ({"Mn": 1, "O": 1}, -385.2, 59.7), "Mn3O4": ({"Mn": 3, "O": 4}, -1387.8, 155.6), "BaZrO3": ({"Ba": 1, "Zr": 1, "O": 3}, -1779.5, 124.7), "ZrO2": ({"Zr": 1, "O": 2}, -1100.6, 50.4),
           "Al2O3": ({"Al": 2, "O": 3}, -1675.7, 50.9), "SiO2_quartz": ({"Si": 1, "O": 2}, -910.7, 41.5)}   # kJ/mol and J/mol K at 298 K (NIST, CRC)

_vmatsaid = lambda w: any("entrop" in x.lower() or "convention" in x.lower() for x in w)   # a warning about the missing entropies

_vmatox = lambda *n: [(k, *_VMATOX[k]) for k in n]

def _vmathop(lat, frac, cut, k):   # exact band matrix in eV: hopping -exp(-(d-2.5)) between all atoms closer than cut (in angstrom)
    import numpy as np, itertools
    n = len(frac); H = np.zeros((n, n), complex)
    for R in itertools.product(range(-3, 4), repeat=3):
        for i in range(n):
            for j in range(n):
                d = np.linalg.norm((np.array(R) + frac[j] - frac[i])@lat)
                if 1e-6 < d < cut: H[i, j] -= math.exp(2.5-d)*np.exp(2j*np.pi*np.dot(k, R))
    return H

def _vmatwan(lat, alat, n, frac, cut, give=True, **kw):
    """write atomic_proj.xml as projwfc.x does after an automatic mesh of pw.x (k wrapped, Cartesian, in units of 2 pi / alat), read it, largest band error in eV at the mesh points (or None), refusal, warnings"""
    import numpy as np, equipoise as eq
    from equipoise import abinitio as ab
    N = len(frac); frac = np.array(frac, float); ks = [np.array([i/n[0], j/n[1], l/n[2]]) for i in range(n[0]) for j in range(n[1]) for l in range(n[2])]; ks = [k - np.rint(k) for k in ks]; f = lambda v: " ".join(f"{x:.15E}" for x in v)
    x = f'<PROJECTIONS><HEADER NUMBER_OF_BANDS="{N}" NUMBER_OF_K-POINTS="{len(ks)}" NUMBER_OF_SPIN_COMPONENTS="1" NUMBER_OF_ATOMIC_WFC="{N}" NUMBER_OF_ELECTRONS="1" FERMI_ENERGY="0.0"/><EIGENSTATES>'
    for k in ks:
        e, v = np.linalg.eigh(_vmathop(lat, frac, cut, k)); x += f'<K-POINT Weight="1">{f(k@np.linalg.inv(lat).T*alat)}</K-POINT><E>{f(e/13.605693122994)}</E><PROJS>' + "".join(f'<ATOMIC_WFC index="{m+1}" spin="1">' + "\n".join(f"{z.real:.16E} {z.imag:.16E}" for z in v[m]) + '</ATOMIC_WFC>' for m in range(N)) + '</PROJS>'
    st = eq.CrystalStructure(lattice_vectors_angstrom=lat, formula="X", sites=[eq.CrystalSite(i, f"X{i}", "X", tuple(q), tuple(q@lat)) for i, q in enumerate(frac)]); I = list(range(1, N+1))
    r, why, w = _vmatask(lambda: ab.parse_qe_atomic_proj_wannier(x + "</EIGENSTATES></PROJECTIONS>", state_indices=I, kgrid=n, **(dict(structure=st, atom_indices_1based=I) if give else {}), **{"energy_window_eV": (-50., 50.), **kw}))
    return (None if r is None else (lambda K: max(float(np.abs(np.linalg.eigvalsh(r["wtb"].bloch_hamiltonian_meV(k, shift_fermi=False))/1e3 - np.linalg.eigvalsh(_vmathop(lat, frac, cut, k))).max()) for k in K))), why, w, ks

def _vmatcell(ib, a, c=None):   # primitive cells in the convention of pw.x
    import numpy as np
    return {1: a*np.eye(3), 2: a/2*np.array([[-1, 0, 1], [0, 1, 1], [-1, 1, 0.]]), 3: a/2*np.array([[1, 1, 1], [-1, 1, 1], [-1, -1, 1.]]), 4: np.array([[a, 0, 0], [-a/2, a*3**.5/2, 0], [0, 0, c or 1.]]), 7: np.array([[a, -a, c or 1.], [a, a, c or 1.], [-a, -a, c or 1.]])/2}[ib]

def _vmatst(lat, sites):   # sites: (label, element, fractional position)
    import numpy as np, equipoise as eq
    lat = np.asarray(lat, float); return eq.CrystalStructure(lattice_vectors_angstrom=lat, formula="X", sites=[eq.CrystalSite(i, l, e, tuple(map(float, f)), tuple(np.asarray(f, float)@lat)) for i, (l, e, f) in enumerate(sites)])

def _vmatstrip(za, zb, mode, wrap, give, phase=True):
    """chain along c = 12 with a bond of 700 meV from A at za up to B at zb one cell below; atomic_proj.xml whose states carry the phases exp(2 pi i k tau) of the positions; returns ((meV, R) of the largest H_AB, function H_AB(kz), warnings) or None"""
    import numpy as np
    from equipoise import abinitio as ab
    wr = lambda k: k - round(k) if wrap else k; x = '<PROJECTIONS><HEADER NUMBER_OF_BANDS="2" NUMBER_OF_K-POINTS="36" NUMBER_OF_SPIN_COMPONENTS="1" NUMBER_OF_ATOMIC_WFC="2" NUMBER_OF_ELECTRONS="1" FERMI_ENERGY="0.0"/><EIGENSTATES>'
    for k in range(36):
        q = wr(k % 4/4); z = -.7*np.exp(2j*np.pi*q*(zb-za-1 if phase else -1)); e, v = np.linalg.eigh(np.array([[.2, z], [np.conj(z), -.2]]))
        x += f'<K-POINT Weight="1">{wr(k//12/3):.15f} {wr(k//4 % 3/3):.15f} {q/3:.15f}</K-POINT><E>{e[0]/13.605693122994:.15E} {e[1]/13.605693122994:.15E}</E><PROJS>' + "".join(f'<ATOMIC_WFC index="{m+1}" spin="1">' + "\n".join(f"{c.real:.16E} {c.imag:.16E}" for c in v[m]) + '</ATOMIC_WFC>' for m in (0, 1)) + '</PROJS>'
    kw = dict(structure=_vmatst(np.diag([4., 4., 12.]), [("A", "A", (0, 0, za)), ("B", "B", (0, 0, zb))]), atom_indices_1based=[1, 2]) if give else dict(orbital_frac_coords=[[0, 0, za], [0, 0, zb]], kpoints_crystal=[[wr(k//12/3), wr(k//4 % 3/3), wr(k % 4/4)] for k in range(36)])
    r, why, w = _vmatask(lambda: ab.parse_qe_atomic_proj_wannier(x + "</EIGENSTATES></PROJECTIONS>", state_indices=[1, 2], kgrid=(3, 3, 4), sublattice_gauge=mode, **kw))
    if r is None: return None
    t = r["wtb"]; h = np.array(t.h_r_meV)/np.array(t.ndegen)[:, None, None]; i = int(np.argmax(np.abs(h[:, 0, 1]))); return (float(abs(h[i][0, 1])), tuple(int(c) for c in t.r_vectors[i])), (lambda k: np.linalg.eigvalsh(t.bloch_hamiltonian_meV((0., 0., k), shift_fermi=False))/1e3), w

def _vmatpdos(path, kres, ef, cen, wid):   # file names and headers as written by projwfc.x
    import numpy as np
    E = np.arange(-2., 14., .01); G = lambda c, w, a: a*np.exp(-.5*((E-c)/w)**2)/w/(2*np.pi)**.5; up, dw = G(cen[0], wid, 5.), G(cen[1], wid, 5.); s = " ".join
    for name, hd in (("x.pdos_tot", "dosup(E) dosdw(E) pdosup(E) pdosdw(E)"), ("x.pdos_atm#1(Fe)_wfc#1(d)", "ldosup(E) ldosdw(E) pdosup(E) pdosdw(E)")):
        L = [("# ik " if kres else "# ") + "E (eV) " + hd]
        for k in range(3 if kres else 1): L += [(f"{k+1:5d} " if kres else "") + f"{e:8.3f} {a:.5E} {b:.5E} {a:.5E} {b:.5E}" for e, a, b in zip(E, up, dw)] + ([""] if kres else [])
        open(os.path.join(path, name), "w").write("\n".join(L) + "\n")
    f = lambda e, c: 5*math.exp(-.5*((e-c)/wid)**2)/wid/(2*math.pi)**.5; o = lambda e, c: 2.5*(1+math.erf((e-c)/wid/2**.5)); return f, o

def _vmatpdos1(path, kres, cen, wid):
    """the same total Gaussians from a run without spin polarisation: one column with both spins; with kresolveddos, projwfc.x gives every k point the weight 1 (the sum of the usual weights is 2), so the column is half as large (partialdos.f90)"""
    import numpy as np
    E = np.arange(-2., 14., .01); y = sum(5.*np.exp(-.5*((E-c)/wid)**2)/wid/(2*np.pi)**.5 for c in cen)*(.5 if kres else 1.)
    for name, hd in (("x.pdos_tot", "dos(E)    pdos(E)"), ("x.pdos_atm#1(Fe)_wfc#1(d)", "ldos(E)   pdos(E)")):
        L = [("# ik   " if kres else "#") + " E (eV)  " + hd]
        for k in range(3 if kres else 1): L += [(f"{k+1:5d} " if kres else "") + f"{e:8.3f} {a:.5E} {a:.5E}" for e, a in zip(E, y)] + ([""] if kres else [])
        open(os.path.join(path, name), "w").write("\n".join(L) + "\n")

_VMATK, _VMATB = KB*1e3, .05788381806   # meV/K, meV/T

class _VmatSpin:
    """spin-1/2 cluster, bonds (u, v, Jxy, Jz[, dr]) in meV, field h (meV) along z, twist k: phase exp(i k dr) on S+_u S-_v"""
    def __init__(s, n, bonds, h=0., k=None, vec=True):
        import numpy as np
        d = 2**n; st = np.arange(d); s.n = n; s.b = (st[:, None] >> np.arange(n)) & 1; z = s.b - .5; H = np.zeros((d, d), complex if k is not None else float); H[st, st] = -h*z.sum(1)
        for u, v, x, jz, *r in bonds:
            H[st, st] += jz*z[:, u]*z[:, v]; a = st[(s.b[:, u] == 0) & (s.b[:, v] == 1)]; t = a ^ (1 << u) ^ (1 << v); p = np.exp(1j*np.dot(k, r[0])) if k is not None else 1.; np.add.at(H, (t, a), .5*x*p); np.add.at(H, (a, t), .5*x*np.conj(p))
        if vec: s.E, s.V = np.linalg.eigh(H)
        else: s.E = np.linalg.eigvalsh(H)
        s.E0 = s.E[0]
    def w(s, T): import numpy as np; x = np.exp(-(s.E-s.E0)/_VMATK/T); return x/x.sum()
    def F(s, T): import numpy as np; return s.E0 - _VMATK*T*math.log(np.exp(-(s.E-s.E0)/_VMATK/T).sum())
    def u(s, T): return float(s.w(T)@s.E)/s.n
    def cv(s, T): p = s.w(T); m = p@s.E; return 8.31446261815324*float(p@(s.E-m)**2)/(_VMATK*T)**2/s.n   # J/mol K per site
    def ent(s, T): return 8.31446261815324*(float(s.w(T)@s.E)-s.F(T))/(_VMATK*T)/s.n
    def op(s, c, ax):   # sum_i c_i S^z_i or S^x_i in eigenstates
        import numpy as np
        d = len(s.E); st = np.arange(d); A = np.zeros((d, d), np.result_type(np.asarray(c), float))
        for i in range(s.n):
            if ax == "z": A[st, st] += c[i]*(s.b[:, i]-.5)
            else: A[st ^ (1 << i), st] += .5*c[i]
        return s.V.conj().T@A@s.V
    def chi(s, c, ax, T):   # static response per site, 1/meV
        import numpy as np
        p = s.w(T); X = np.abs(s.op(c, ax))**2; e = s.E[:, None]-s.E[None]; q = np.where(np.abs(e) < 1e-9, 1, e); K = np.where(np.abs(e) < 1e-9, p[:, None]/_VMATK/T, (p[None]-p[:, None])/q); return float((X*K).sum())/s.n

def _vmatrho(n, b, T, area):   # spin stiffness: second derivative of the free energy with the twist angle, mean of x and y
    e = .05; f = lambda v: _VmatSpin(n, b, k=v, vec=False).F(T); f0 = f((0, 0, 0)); return sum(f([e*(i == a) for i in range(3)]) + f([-e*(i == a) for i in range(3)]) - 2*f0 for a in (0, 1))/2/e**2/area

def _vmatspec(n, b, **k): import equipoise as eq, numpy as np; return eq.SpinModelSpec(family="custom_spin_lattice", num_spins=n, custom_bonds=[(u, v, np.diag([x, x, z])) for u, v, x, z, *_ in b], **k)

class _VmatImp:
    """own exact diagonalisation of one correlated level with bath levels (energies relative to the chemical potential mu, field h on the correlated level only); Green function, self-energy, susceptibilities"""
    def __init__(s, U, ed, mu, eb, vb, kT, h=0.):
        import numpy as np
        L = 1+len(eb); I, Z, a = np.eye(2), np.diag([1., -1.]), np.array([[0, 1.], [0, 0]]); c = []
        for k in range(2*L):
            m = np.eye(1)
            for j in range(2*L): m = np.kron(m, Z if j < k else a if j == k else I)
            c.append(m)
        n = [x.T@x for x in c]; H = U*n[0]@n[L]
        for o, sg in ((0, -1), (L, 1)):
            H = H + (ed-mu+sg*h/2)*n[o]
            for k in range(1, L): H = H + eb[k-1]*n[o+k] + vb[k-1]*(c[o].T@c[o+k]+c[o+k].T@c[o])
        s.E, s.V = np.linalg.eigh(H); s.kT = kT; w = np.exp(-(s.E-s.E[0])/kT); s.lnZ0 = math.log(w.sum()); s.lnZ = s.lnZ0-s.E[0]/kT; s.w = w/w.sum(); s.sz = sum(n[k]-n[k+L] for k in range(L))/2; s.sx = sum(c[k].T@c[k+L]+c[k+L].T@c[k] for k in range(L))/2; s.c = c[0]; s.mu, s.ed, s.eb, s.vb = mu, ed, np.asarray(eb, float), np.asarray(vb, float)
    def G(s, z):
        import numpy as np
        a = s.V.T@s.c@s.V; W = (s.w[:, None]+s.w[None])*a*a; d = s.E[None]-s.E[:, None]; m = np.abs(W) > 1e-13; return np.array([(W[m]/(v-d[m])).sum() for v in np.atleast_1d(z)])
    def S(s, z): return z+s.mu-s.ed-(s.vb**2/(z[:, None]-s.eb)).sum(1)-1/s.G(z)
    def chi(s, O):
        import numpy as np
        o = s.V.T@O@s.V; d = s.E[:, None]-s.E[None]; f = np.abs(d) < 1e-10; K = np.where(f, s.w[:, None]/s.kT, (s.w[None]-s.w[:, None])/np.where(f, 1., d)); return float((K*o*o).sum()-(s.w@np.diag(o))**2/s.kT)

def _vmatbethe(z, D): import numpy as np; q = np.sqrt(z*z-D*D+0j); q = np.where((q*np.conj(z)).real < 0, -q, q); return 2*(z-q)/D**2

def _vmatspec1(parts, lim=14., n=28001):
    """sum of semicircles ('s', weight, centre, half width) and Gaussians ('g', weight, centre, width): grid, density, and the exact function int rho/(z - x)"""
    import numpy as np
    x = np.linspace(-lim, lim, n); dx = x[1]-x[0]; r = 0*x
    for k, a, c, s in parts: y = np.sqrt(np.maximum(s*s-(x-c)**2, 0)) if k == "s" else np.exp(-.5*((x-c)/s)**2); r = r + a*y/(y.sum()*dx)
    return x, r, lambda z: np.array([(r/(v-x)).sum()*dx for v in np.atleast_1d(z)])

_vmatL1 = lambda a, b: float(abs(a-b).sum()/abs(b).sum())

def _vmatsaidA(r, w): a = getattr(r, "causality_audit", None) or getattr(r, "audit", None) or {}; return bool(w) or bool(a.get("warnings"))

def _vmatflex(U, kT, n, nk, nf, **k):
    import numpy as np, equipoise as eq
    from equipoise.fluctuation_flex import run_flex
    from equipoise.fluctuation_pairing import hubbard_kernel
    w = eq.WannierTightBinding(num_wann=1, r_vectors=np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]]), ndegen=np.ones(5, int), h_r_meV=np.array([[[0.]]]+[[[-150.]]]*4, complex), orbital_site_indices=[0], orbital_labels=["s"]); return w, run_flex(w, hubbard_kernel([0], U), density=n, kT=kT, nk=nk, n_freq=nf, **k)

@check("V16-159", "own diagonalisation: response to a field along x in the pattern of the XY order (alternating for Jxy > 0, uniform for Jxy < 0), which decides T_N of layered XY magnets; Jz of the other sign must not change the pattern; 2x4 ladder and 6-ring at 4 K, random couplings, C++ and Python path; equal signs as control")
def _():
    import numpy as np, equipoise as eq
    g = _vmatrng(25); lad = [(i, i+1) for i in (0, 1, 2, 4, 5, 6)] + [(i, i+4) for i in range(4)]; ring = [(i, (i+1) % 6) for i in range(6)]; ps = [(-1)**(i % 4+i//4) for i in range(8)]; pr = [(-1)**i for i in range(6)]; out = []; ok = True
    for nm, B, p, x, z in (("ladder", lad, ps, 1., -.3), ("ladder", lad, ps, -1., .3), ("ring", ring, pr, .9, -float(g.uniform(.05, .6))), ("ladder", lad, ps, 1., .3)):
        b = [(u, v, x, z) for u, v in B]; n = len(p); e = _VmatSpin(n, b).chi(p if x > 0 else [1]*n, "x", 4.); V = []
        for cpp in (True, False):
            v = [float(eq.run_sse_thermodynamics(_vmatspec(n, b), [4.], n_therm=300, n_sweeps=4000 if cpp else 600, seed=s, use_cpp=cpp).transverse_staggered_susceptibility_per_meV[0]) for s in (1, 2, 3)]; m = float(np.mean(v)); V.append(m); ok &= abs(m-e) < .1*e + 4*float(np.std(v, ddof=1))/3**.5
        out.append(f"{nm} Jxy = {x:g}, Jz = {z:.2f}: {V[0]:.3f} (C++), {V[1]:.3f} (Python), exact {e:.3f}")
    return bool(ok), "; ".join(out) + " per meV"

@check("V16-160", "one and the same SSE run, 8-site ring: S(pi,w) and 1/T1 must not depend on the frequency window that is asked for; own diagonalisation broadened by 0.8 meV within 35 % at 1 meV, and 1/T1 of the default window within 25 % (a warning ok); windows 0...2, 0...1, -2...2, random upper edge; -12...12 meV as control (no warning)")
def _():
    import numpy as np, equipoise as eq
    g = _vmatrng(26); n, J, T = 8, 2., 20.; b = [(i, (i+1) % n, J, J) for i in range(n)]; r = eq.run_sse_thermodynamics(_vmatspec(n, b, site_positions=[[float(i), 0, 0] for i in range(n)]), [T], q_vectors=[[.25*math.pi*k, 0, 0] for k in (4, 2, 0, 1, 3, 5, 6, 7)], n_matsubara=8, n_therm=500, n_sweeps=12000, seed=8)  # all of them: 1/T1 is the mean
    c = _VmatSpin(n, b); W = 2*math.pi*np.abs(c.op([(-1)**i for i in range(n)], "z"))**2*c.w(T)[None]/n; D = c.E[:, None]-c.E[None]; e = float((W*np.exp(-.5*((1-D)/.8)**2)/.8/(2*math.pi)**.5).sum()); f = lambda w: eq.continue_sse_dynamical_structure_factor(r, omegas_meV=w, nmr_isotope="63Cu"); T1 = float(f(None).nmr_inv_t1_s_inv); out = []; ok = True; h = float(g.uniform(1.2, 3.))
    for a, z in ((0, 2), (0, 1), (-2, 2), (0, h), (-12, 12)):
        k, why, w = _vmatask(lambda: f(np.linspace(a, z, 81))); s = float(np.interp(1., k.omegas_meV, k.sqw_zz_per_meV[0])) if k else float("nan"); t = float(k.nmr_inv_t1_s_inv) if k else float("nan"); good = abs(s/e-1) < .35 and abs(t/T1-1) < .25; ok &= good and not w if z == 12 else good or k is None or bool(w); out.append(f"{a}...{z:.3g} meV: S = {s:.3g}, 1/T1 = {t:.3g}{' (warning)' if w else ''}")
    return bool(ok), "; ".join(out) + f" (S exact {e:.3g} per meV; 1/T1 = {T1:.4g} 1/s from the default window)"

@check("V16-161", "T_N where alpha z J' chi(T) = 1, with a known curve chi(T) = c exp(a/T) put into the result: the root is ln(alpha z J' c) = -a/T_N; if the grid ends below T_N, the answer must be that root or a warning or NaN, not a number with error 0; two grids, random curve, and the crossing routine for a cubic magnet with a grid above and below T_N = 0.946 J (0 K is wrong there); full grid as control (no warning)")
def _():
    import numpy as np, equipoise as eq, dataclasses
    g = _vmatrng(28); out = []; ok = True; J = np.eye(3); sq = lambda L: eq.CrystalSpinGraph.from_unit_cell([[1., 0], [0, 1.]], [[0., 0]], [(0, 0, (1, 0), {"J_tensor": J}), (0, 0, (0, 1), {"J_tensor": J})], shape=(L, L)).to_spec()
    for nm, x, a, c, Jp in (("grid ends below T_N", (.2, .22, .25, .28), 1.4, .4, .08), ("grid ends below T_N", (.3, .33, .36), 1.1, .6, .1), ("random curve", (.2, .24, .28), float(g.uniform(1., 1.6)), .5, .1), ("grid holds T_N", (.3, .4, .5, .6, .7, .85, 1.), 1.4, .4, .08)):
        T = np.array(x)/_VMATK; r = [eq.run_sse_thermodynamics(sq(L), T, n_therm=30, n_sweeps=60, seed=L) for L in (4, 6)]; ch = c*np.exp(a/np.array(x)); r = [dataclasses.replace(q, transverse_staggered_susceptibility_per_meV=ch.copy(), transverse_staggered_susceptibility_err_per_meV=.01*ch) for q in r]
        e = -a/math.log(.8*2*Jp*c); q, why, w = _vmatask(lambda: eq.estimate_quasi2d_neel_temperature(r[1], Jp, sse_2d_small=r[0], alpha_rpa=.8, z_perp=2)); t = q.neel_temperature_K*_VMATK if q else float("nan"); s = q.neel_temperature_err_K*_VMATK if q else 0.
        ok &= abs(t-e) < .03*e and not w if max(x) > .9 else abs(t-e) < .03*e or q is None or t != t or bool(w) or (s > 0 and abs(t-e) < 3*s); out.append(f"{nm} {x[0]}-{x[-1]} J: T_N = {t:.3f}({s:.3f}) J (exact {e:.3f}){' (warning)' if w else ''}")
    for x in ((1.3, 1.5, 1.8), (.4, .5, .6)):
        r = [eq.run_sse_thermodynamics(eq.CrystalSpinGraph.from_unit_cell(np.eye(3), [[0., 0, 0]], [(0, 0, tuple(int(i == k) for i in range(3)), {"J_tensor": J}) for k in range(3)], shape=(L,)*3).to_spec(), np.array(x)/_VMATK, n_therm=100, n_sweeps=300, seed=L) for L in (4, 6)]
        q, why, w = _vmatask(lambda: eq.estimate_3d_sse_winding_crossing(r[0], 4., r[1], 6.)); t = float(q["neel_temperature_K"]) if q else float("nan"); ok &= t != t or bool(w); out.append(f"cubic magnet, grid {x[0]}-{x[-1]} J: T_N = {t:.3g} K{' (warning)' if w else ''}")
    return bool(ok), "; ".join(out)

@check("V16-162", "exact u(T) and C(T) of own 8-site rings (diagonalisation) put into the result: entropy from reconstruct_sse_thermodynamic_curves within 3 of its own error bars + 0.03 J/mol K, and C returned within 15 % (+ 3 error bars), when the grid starts above the peak of C; or a refusal or a warning; other units (0.03 and 3 meV) and a random coupling; grid from far below the peak as control (no warning, error bar below 0.3)")
def _():
    import numpy as np, equipoise as eq, dataclasses
    from equipoise import sse_qmc as q
    g = _vmatrng(29); out = []; ok = True; X = np.array([.4, .55, .75, 1., 1.3, 1.6, 2., 2.5, 3.2, 4., 5., 6.5, 8.5, 11., 15., 20., 30.])/5   # in units of J/k_B
    for nm, J, x0 in (("AF ring 0.25 meV", .25, .7), ("FM ring -0.4 meV", -.4, .4), ("AF ring 0.03 meV", .03, .4), ("AF ring 3 meV", 3., .4), ("AF ring", float(g.uniform(.1, .6)), .6), ("AF ring 0.4 meV, from 0.08 J", .4, 0.)):
        T = X[X >= x0]*abs(J)/_VMATK; c = _VmatSpin(8, [(i, (i+1) % 8, J, J) for i in range(8)]); S, C = (np.array([f(t) for t in T]) for f in (c.ent, c.cv)); r = eq.run_sse_thermodynamics(_vmatspec(8, [(i, (i+1) % 8, J, J) for i in range(8)]), T, n_therm=20, n_sweeps=60, seed=1)
        r = dataclasses.replace(r, internal_energy_per_site_meV=np.array([c.u(t) for t in T]), specific_heat_J_per_mol_K=C, internal_energy_err_meV=np.full(len(T), 1e-5*abs(J)), specific_heat_err_J_per_mol_K=np.full(len(T), 1e-3)); y, why, w = _vmatask(lambda: q.reconstruct_sse_thermodynamic_curves(r, zero_field_time_reversal=True))
        if y is None: ok &= x0 > 0; out.append(f"{nm} from {T[0]:.3g} K: refused"); continue
        dS = y.entropy_J_per_mol_K-S; e = y.entropy_err_J_per_mol_K; dC = y.specific_heat_J_per_mol_K-C; ce = np.nan_to_num(np.asarray(getattr(y, "specific_heat_err_J_per_mol_K", 0.)))*np.ones(len(T)); good = bool(np.all(np.abs(dS) <= 3*e+.03) and np.all(np.abs(dC) <= .15*C+3*ce+.1)); i = int(np.argmax(np.abs(dS)-3*e)); ok &= good and not w and float(e.max()) < .3 if x0 == 0 else good or bool(w)
        out.append(f"{nm} from {T[0]:.3g} K: S off by {dS[i]:+.3f} (error bar {e[i]:.3f}), C({T[0]:.3g} K) = {y.specific_heat_J_per_mol_K[0]:.2f} (exact {C[0]:.2f}){' (warning)' if w else ''}")
    return bool(ok), "; ".join(out) + " J/mol K"

@check("V16-163", "layers without any coupling between them have no three-dimensional order, whichever lattice vector points from layer to layer: estimate_3d_sse_winding_crossing must give NaN, 0 or a warning; Heisenberg and XY layers with the stacking vector first or second; cubic antiferromagnet T_N = 0.946 J (Sandvik 1998) as control (no warning)")
def _():
    import numpy as np, equipoise as eq
    out = []; ok = True
    def run(L, ax, Jp, Jz, Ts): return eq.run_sse_thermodynamics(eq.CrystalSpinGraph.from_unit_cell(np.eye(3)[[[2, 0, 1], [0, 2, 1], [0, 1, 2]][ax]], [[0., 0, 0]], [(0, 0, tuple(int(i == k) for i in range(3)), {"J_tensor": np.diag([1., 1., Jz])*(Jp if k == ax else 1.)}) for k in range(3) if k != ax or Jp], shape=(L, L, L)).to_spec(), np.array(Ts)/_VMATK, n_therm=150, n_sweeps=700, seed=L)
    for nm, ax, Jp, Jz, Ts in (("Heisenberg layers, stacking vector first", 0, 0., 1., (.3, .4, .5, .6, .7)), ("Heisenberg layers, second", 1, 0., 1., (.3, .4, .5, .6, .7)), ("XY layers, first", 0, 0., 0., (.35, .45, .55, .65, .75)), ("cubic antiferromagnet", 2, 1., 1., (.75, .85, .95, 1.05, 1.15))):
        a, b = (run(L, ax, Jp, Jz, Ts) for L in (4, 6)); r, why, w = _vmatask(lambda: eq.estimate_3d_sse_winding_crossing(a, 4., b, 6.)); t = float(r["neel_temperature_K"])*_VMATK if r else float("nan"); ok &= abs(t-.946) < .15 and not w if Jp else (r is None or t != t or t == 0 or bool(w)); out.append(f"{nm}: T_N = {t:.3f} J{' (warning)' if w else ''}")
    return bool(ok), "; ".join(out) + " (exact: none, none, none, 0.946 J)"

@check("V16-164", "spin stiffness = second derivative of the free energy with a twist angle, own diagonalisation of the same torus; built-in lattice families on tori that are at most two cells wide: triangular 2x4 and 2x2, kagome 1x3, honeycomb 2x2 with third neighbours (refusal or warning ok); random anisotropy; triangular 3x3 as control (no warning)")
def _():
    import numpy as np, equipoise as eq
    g = _vmatrng(30); s3 = 3**.5; out = []; ok = True
    def tri(L, M): ix = lambda i, j: M*(i % L)+j % M; return L*M, [(ix(i, j), ix(i+p, j+q), (p+.5*q, q*s3/2, 0)) for i in range(L) for j in range(M) for p, q in ((1, 0), (0, 1), (-1, 1))], L*M*s3/2
    def kag(L, M):   # cell vectors of length 1, sites at 0, a1/2, a2/2
        ix = lambda i, j, s: 3*(M*(i % L)+j % M)+s; B = [(0, 1, 0, 0), (0, 2, 0, 0), (1, 2, 0, 0), (1, 0, 1, 0), (2, 0, 0, 1), (2, 1, -1, 1)]; pos = [(0, 0), (.5, 0), (.25, s3/4)]
        return 3*L*M, [(ix(i, j, a), ix(i+p, j+q, b), (pos[b][0]-pos[a][0]+p+.5*q, pos[b][1]-pos[a][1]+q*s3/2, 0)) for i in range(L) for j in range(M) for a, b, p, q in B], L*M*s3/2
    def hon(L, M):   # A at 0, B at t; third neighbours marked by 1
        ix = lambda i, j, s: 2*(M*(i % L)+j % M)+s; return 2*L*M, [(ix(i, j, 0), ix(i+p, j+q, 1), (p+.5*q-.5, (q-1/3)*s3/2, 0), f) for i in range(L) for j in range(M) for p, q, f in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 1), (-1, 1, 1), (1, -1, 1))], L*M*s3/2
    z = -float(g.uniform(.2, 1.))
    for nm, fam, (n, B, A), L, M, jz in (("triangular 2x4", "triangular_2d", tri(2, 4), 2, 4, -.5), ("triangular 2x2", "triangular_2d", tri(2, 2), 2, 2, -.5), ("kagome 1x3", "kagome_2d", kag(1, 3), 1, 3, -.5), (f"triangular 2x4, Jz = {z:.2f}", "triangular_2d", tri(2, 4), 2, 4, z), ("honeycomb 2x2, J3 = -0.5", "jkgamma_j3", hon(2, 2), 2, 2, None), ("triangular 3x3", "triangular_2d", tri(3, 3), 3, 3, -.5)):
        h = jz is None; e = _vmatrho(n, [(u, v, *((-.5,)*2 if f and f[0] else (-1.2, -1.2 if h else jz)), d) for u, v, d, *f in B], 6., A)
        q, why, w = _vmatask(lambda: [float(eq.run_sse_thermodynamics(eq.SpinModelSpec(family=fam, l1=L, l2=M, J=-1.2, boundary="torus", **(dict(K=0., Gamma=0., J3=-.5) if h else dict(Jz=jz))), [6.], n_therm=300, n_sweeps=6000, seed=s).spin_stiffness_2d_meV[0]) for s in (3, 4, 5)]); m = float(np.mean(q)) if q else float("nan")
        ok &= abs(m-e) < .05*e+4*float(np.std(q or [0], ddof=0))/2**.5 and not ("3x3" in nm and w) or ("3x3" not in nm and (q is None or bool(w))); out.append(f"{nm}: " + (f"{m:.4f}" if q else "refused") + f" (exact {e:.4f}){' (warning)' if w else ''}")
    return bool(ok), "; ".join(out) + " meV"

@check("V16-165", "one layer written as a 3D cell without any bond along the third axis: spin stiffness from own diagonalisation with a twist does not depend on whether that axis is called periodic or open, nor on which axis it is (refusal, NaN or warning ok); 2x4 and 2x3 layers, random anisotropy; open third axis as control (no warning)")
def _():
    import numpy as np, equipoise as eq
    g = _vmatrng(31); out = []; ok = True
    for nm, M, ax, bc, jz in (("2x4, third axis periodic", 4, 2, "periodic", -.5), ("2x4, layer in the bc plane, periodic", 4, 0, "periodic", -.5), ("2x3, third axis periodic", 3, 2, "periodic", -float(g.uniform(.2, .9))), ("2x4, third axis open", 4, 2, "open", -.5)):
        ix = lambda i, j: M*(i % 2)+j % M; b = [(ix(i, j), ix(i+p, j+q), -1.2, jz, (2.*p, 1.*q, 0)) for i in range(2) for j in range(M) for p, q in ((1, 0), (0, 1))]; e = _vmatrho(2*M, b, 6., 4.*M); J = np.diag([-1.2, -1.2, jz]); o = {2: [0, 1, 2], 0: [2, 0, 1]}[ax]   # o[k] = direction of cell vector k
        lat = np.array([[2., 0, 0], [0, 1., 0], [0, 0, 7.]]) if ax == 2 else np.array([[7., 0, 0], [0, 2., 0], [0, 0, 1.]]); sh = (2, M, 1) if ax == 2 else (1, 2, M); per = tuple(bc if k == ax else "periodic" for k in range(3)); R = [(1, 0, 0), (0, 1, 0)] if ax == 2 else [(0, 1, 0), (0, 0, 1)]
        q, why, w = _vmatask(lambda: [float(eq.run_sse_thermodynamics(eq.CrystalSpinGraph.from_unit_cell(lat, [[0., 0, 0]], [(0, 0, r, {"J_tensor": J}) for r in R], shape=sh, bc=per).to_spec(), [6.], n_therm=300, n_sweeps=6000, seed=s).spin_stiffness_2d_meV[0]) for s in (3, 4, 5)]); m = float(np.mean(q)) if q else float("nan")
        ok &= abs(m-e) < .05*e+4*float(np.std(q or [0]))/2**.5 and not (bc == "open" and w) or (bc == "periodic" and (q is None or m != m or bool(w))); out.append(f"{nm}: " + (f"{m:.4f}" if q else "refused") + f" (exact {e:.4f}){' (warning)' if w else ''}")
    return bool(ok), "; ".join(out) + " meV"

@check("V16-166", "bands of the model from which the file was written, at the mesh points of the file; the unit of the k points is 2 pi/alat, and alat differs from |a1| in fcc and body-centred cells and after a relaxation of the cell; "
       "fcc and bcc on 3x3x3, 4x4x4 and 5x5x5, body-centred tetragonal, relaxed cubic and hexagonal cells, a random relaxed cell; hexagonal cell with alat = |a1| as control")
def _():
    g = _vmatrng(10); s = float(g.uniform(.96, 1.04)); L = _vmatcell; out = []; ok = True; two = [[0, 0, 0], [1/3, 2/3, .5]]
    for nm, lat, alat, n, fr, cut in (("fcc", L(2, 4.05), 4.05, (3, 3, 3), [[0, 0, 0]], 3.), ("fcc", L(2, 4.05), 4.05, (4, 4, 4), [[0, 0, 0]], 3.), ("fcc", L(2, 4.05), 4.05, (5, 5, 5), [[0, 0, 0]], 3.), ("bcc", L(3, 2.87), 2.87, (3, 3, 3), [[0, 0, 0]], 2.6), ("bcc", L(3, 2.87), 2.87, (4, 4, 4), [[0, 0, 0]], 2.6), ("rocksalt", L(2, 4.2), 4.2, (3, 3, 3), [[0, 0, 0], [.5, .5, .5]], 3.1),
                                      ("bct", L(7, 3.9, 13.2), 3.9, (4, 4, 4), [[0, 0, 0]], 4.), ("cubic, relaxed by -1 %", .99*L(1, 3.9), 3.9, (4, 4, 4), [[0, 0, 0]], 4.), (f"hexagonal, scaled by {s:.3f}", s*L(4, 3.1, 5.), 3.1, (3, 3, 3), two, 3.3), ("hexagonal", L(4, 3.1, 5.), 3.1, (3, 3, 3), two, 3.2)):
        E, why, w, ks = _vmatwan(lat, alat, n, fr, cut); e = E(ks) if E else float("nan"); ok &= e < 1e-3; out.append(f"{nm} {n[0]}x{n[1]}x{n[2]}: " + (f"{e:.3f} eV" if E else "refused, " + why[:60]))
    return bool(ok), "largest band error " + "; ".join(out)

@check("V16-167", "file read without a structure: the bands between the mesh points must be those of the model (range of the hopping well inside the mesh), or a warning that the cell is unknown; the k points of the file fix the shape of the cell; with the structure right and without a warning; hexagonal layer with two shells on 3x3 and 4x4, rhombic layer with a random angle; square layer as control")
def _():
    import numpy as np
    g = _vmatrng(11); K = [np.array([.13, .31, 0.]), np.array([.41, -.22, 0.]), np.array([.05, .24, 0.])]; out = []; ok = True; p = math.radians(float(g.uniform(112, 118))); rh = np.array([[3.3, 0, 0], [3.3*math.cos(p), 3.3*math.sin(p), 0], [0, 0, 20.]])
    for nm, lat, n, cut in (("hexagonal", _vmatcell(4, 3.3, 20.), (3, 3, 1), 5.8), ("hexagonal", _vmatcell(4, 3.3, 20.), (4, 4, 1), 5.8), (f"rhombic, {math.degrees(p):.0f} degrees", rh, (4, 4, 1), 6.3), ("square", np.diag([3.3, 3.3, 20.]), (4, 4, 1), 4.7)):
        a, b = (_vmatwan(lat, 3.3, n, [[0, 0, 0]], cut, give=q) for q in (False, True)); e, f = (x[0](K) if x[0] else float("nan") for x in (a, b)); ok &= (e < 2e-3 or a[0] is None or bool(a[2])) and f < 2e-3 and not b[2]
        out.append(f"{nm} {n[0]}x{n[1]}: {e:.3f} eV{' (warning)' if a[2] else ''}, with structure {f:.3f}{' (warning)' if b[2] else ''}")
    return bool(ok), "largest band error: " + "; ".join(out)

@check("V16-168", "strip gauge with a structure: atoms A at 0.10 and B at 0.85 of c = 12, bond of 3 A from A down to B of the cell below, so H_AB sits at R = (0,0,-1) of the structure that was given (R = 0 would be a bond of 9 A); 'strip_plus' and 'auto', random positions (refusal or warning ok); 'none' with a file without position phases, and positions 0.10 and 0.40, as controls")
def _():
    g = _vmatrng(15); out = []; ok = True
    for za, zb, mode in ((.10, .85, "strip_plus"), (.10, .85, "auto"), (float(g.uniform(.05, .15)), float(g.uniform(.8, .9)), "strip_plus"), (.10, .85, "none"), (.10, .40, "strip_plus")):
        r = _vmatstrip(za, zb, mode, False, True, mode != "none"); (h, R), w = (r[0], r[2]) if r else ((0., None), []); good = R == (0, 0, -1) and abs(h-700) < 1; ok &= good and not w if mode == "none" or zb < .5 else good or r is None or bool(w); out.append(f"{mode}, z = {za:.2f} and {zb:.2f}: " + (f"H_AB = {h:.0f} meV at R = {R}{' (warning)' if w else ''}" if r else "refused"))
    return bool(ok), "; ".join(out) + " (exact 700 meV at (0, 0, -1))"

@check("V16-169", "strip gauge with the k points as pw.x writes them, wrapped to -1/2...1/2: the phase exp(2 pi i k tau) belongs to the k of the file, not to k + 1; flat bands +-sqrt(0.2^2 + 0.7^2) eV of isolated dimers between the mesh points; 'strip_plus' and 'auto', positions only and random positions (refusal or warning ok); k in 0...1, and k in 0...1 with positions 0.10 and 0.40, as controls")
def _():
    import numpy as np
    g = _vmatrng(23); out = []; ok = True; e0 = .53**.5
    for za, zb, mode, wrap, give in ((.10, .85, "strip_plus", True, True), (.10, .85, "auto", True, True), (.25, .8, "strip_plus", True, False), (float(g.uniform(.05, .15)), float(g.uniform(.65, .9)), "strip_plus", True, True), (.10, .85, "strip_plus", False, True), (.10, .40, "strip_plus", False, True)):
        r = _vmatstrip(za, zb, mode, wrap, give); d = max(float(np.abs(r[1](k)-np.array([-e0, e0])).max()) for k in (.125, .31, .6)) if r else float("nan"); ok &= (d < 2e-3 and not (zb < .5 and r[2])) or (wrap and (r is None or bool(r[2]))); out.append(f"{mode}, z = {za:.2f} and {zb:.2f}, {'wrapped' if wrap else '0...1'}: " + (f"{d:.3f} eV{' (warning)' if r[2] else ''}" if r else "refused"))
    return bool(ok), "largest band error " + "; ".join(out)

@check("V16-170", "an energy window that holds fewer bands than there are orbitals cannot give the model: refusal, NaN or a warning; windows above and below all bands, random window, and a window that holds only one of the two bands of a two-orbital cell; the window that holds all bands as control (exact bands, no warning)")
def _():
    import numpy as np
    g = _vmatrng(12); lo = float(g.uniform(20, 90)); out = []; ok = True; one = (3.9*np.eye(3), 3.9, (3, 3, 3), [[0, 0, 0]], 4.); two = (np.diag([3.9, 4.2, 5.]), 3.9, (4, 4, 1), [[0, 0, 0], [.3, .1, .4]], 4.)
    for nm, C, win in (("one orbital", one, (50., 60.)), ("one orbital", one, (-60., -50.)), ("one orbital", one, (lo, lo+5)), ("two orbitals", two, None), ("one orbital", one, (-50., 50.)), ("two orbitals", two, (-50., 50.))):
        q = np.array([np.linalg.eigvalsh(_vmathop(C[0], np.array(C[3], float), C[4], np.array([a/C[2][0], b/C[2][1], c/C[2][2]]))) for a, b, c in np.ndindex(*C[2])]); win = win or (float(q[:, 1].min())-.01, 50.); nb = ((q >= win[0]) & (q <= win[1])).sum(1)
        E, why, w, ks = _vmatwan(*C, energy_window_eV=win); e = E(ks) if E else float("nan"); full = min(nb) == len(C[3])
        ok &= e < 1e-3 and not w if full else (E is None or e != e or bool(w)); out.append(f"{nm}, window {win[0]:.3g} to {win[1]:.3g} eV with {min(nb)} to {max(nb)} bands: " + ("refused" if E is None else f"model returned, band error {e:.3f} eV{' (warning)' if w else ', no warning'}"))
    return bool(ok), "; ".join(out)

@check("V16-171", "strongly bound alloy films, equilibria built from their own exact answer (element potentials and 1.0000 mmol of an alloy of given composition chosen, feed computed from them): amount, composition and zero driving force of the deposit must come back; "
       "(Mg,Zn)O, (Al,Ga)N, a random (Mg,Zn)O point; (Ga,In)As as control")
def _():
    g = _vmatrng(1); out = []; ok = True
    for nm, T, P, y, om in (("(Mg,Zn)O", 750., .05, .5, 0.), ("(Mg,Zn)O", 900., 1., .7, 0.), ("(Al,Ga)N", 950., 1., .75, .04), ("(Al,Ga)N", 750., .05, .5, 0.), ("(Mg,Zn)O", float(g.uniform(750, 1000)), float(10**g.uniform(-1.5, 0)), float(g.uniform(.25, .75)), float(g.uniform(0, .04))), ("(Ga,In)As", 850., .2, .4, .02)):
        a, b, gas, free = _VMATALLOY[nm]; f, lam = _vmatmake(T, P, gas, free(P), [(1e-3, {a: 1-y, b: y}, om)]); r, n, B = _vmatcvd(T, P, gas, [(a, b, om)], f)
        q, x, d = n.get("ss", 0.), r.solid_solution_site_fractions["ss"][B], r.driving_forces_eV_per_fu["ss"]; ok &= abs(q/1e-3-1) < .01 and abs(x-y) < .01 and abs(d) < .01
        out.append(f"{nm} {T:.0f} K {P:.2g} bar: {1e3*q:.3f} mmol, y = {x:.3f} (exact 1.000, {y:.3f}), driving force {d:+.3f} eV (exact 0)")
    return bool(ok), "; ".join(out)

@check("V16-172", "two metals, two solids deposited together, equilibria built from their own exact answer: a deposited phase has driving force 0 and that of every other candidate follows from the chosen element potentials; MgO + MgAl2O4, SrO + SrTiO3, HfO2 + HfSiO4, "
       "a random MgO + MgAl2O4 point; HfO2 alone as control")
def _():
    g = _vmatrng(2); out = []; ok = True; mg = (["Ar", "O2", "Mg", "Al", "AlO"], ["MgO(s)", "Al2O3(s)", "MgAl2O4(s)"]); hf = (["Ar", "O2", "Hf", "HfO", "Si", "SiO"], ["HfO2(s)", "SiO2(s)", "HfSiO4(s)"])
    for (gas, cand), T, P, x, dep in ((mg, 1100., .01, .02, {"MgO(s)": 7.5e-4, "MgAl2O4(s)": 5e-5}), (mg, 950., .3, .01, {"MgO(s)": 3e-5, "MgAl2O4(s)": 4e-4}), ((["Ar", "O2", "Sr", "Ti", "TiO"], ["SrO(s)", "TiO2(s)", "SrTiO3(s)"]), 1000., .1, .01, {"SrO(s)": 2e-4, "SrTiO3(s)": 1e-4}),
                                      (hf, 1000., .1, .01, {"HfO2(s)": 2e-4, "HfSiO4(s)": 1e-4}), (mg, float(g.uniform(850, 1300)), float(10**g.uniform(-1.5, 0)), .01, {"MgO(s)": float(10**g.uniform(-4.5, -3)), "MgAl2O4(s)": float(10**g.uniform(-4.5, -3))}), ((["Ar", "O2", "Hf", "HfO"], ["HfO2(s)"]), 1000., .1, .01, {"HfO2(s)": 2e-4})):
        f, lam = _vmatmake(T, P, gas, {"O2": x*P}, [(n, s) for s, n in dep.items()]); r, n, _ = _vmatcvd(T, P, gas, cand, f); ex = {s: 0. if s in dep else _vmatg(s, T) - sum(lam[e]*c for e, c in _VMATD[s][0].items()) for s in cand}
        d = r.driving_forces_eV_per_fu; w = max(cand, key=lambda s: abs(d[s]-ex[s]) if d[s] == d[s] else 9e9); ok &= abs(d[w]-ex[w]) < .01 and all(abs(n.get(s, 0.)/q-1) < .01 for s, q in dep.items()); out.append(f"{'+'.join(dep)} {T:.0f} K {P:.2g} bar: largest error at {w}, {d[w]:+.3f} eV (exact {ex[w]:+.3f})")
    return bool(ok), "; ".join(out)

@check("V16-173", "a shift of the energy zero of each element (here to total energies of pseudopotential size, some hundred eV per atom) cancels in every reaction, so no amount may change; Mg-Al-O in excess O2, amounts by counting atoms or built from their own exact answer")
def _():
    g = _vmatrng(3); out = []; ok = True; gas = ["Ar", "O2", "Mg", "Al", "AlO"]; cand = ["MgO(s)", "Al2O3(s)", "MgAl2O4(s)"]; A = dict(Mg=-200., Al=-55., O=-430., Ar=-580.); B = dict(Mg=-460., Al=-537., O=-560., Ar=-600.)
    for T, P, x, dep, sh in ((1486., .1, .02, {"MgO(s)": 2.05e-5, "MgAl2O4(s)": 1.85e-5}, A), (1423., .178, .01, {"Al2O3(s)": 1.1e-5, "MgAl2O4(s)": 2.7e-5}, A), (1114., .023, .01, {"MgO(s)": 1.5e-5, "MgAl2O4(s)": 1.2e-5}, B)) + ((float(g.uniform(900, 1450)), float(10**g.uniform(-1.5, -.5)), .01, {"MgO(s)": float(10**g.uniform(-5, -3.5)), "MgAl2O4(s)": float(10**g.uniform(-5, -3.5))}, A),):
        f, lam = _vmatmake(T, P, gas, {"O2": x*P}, [(n, s) for s, n in dep.items()]); t = []
        for o in ({}, sh): n = _vmatcvd(T, P, gas, cand, f, o)[1]; t.append(n); ok &= all(abs(n.get(s, 0.)/q-1) < .01 for s, q in dep.items()) and all(v < 1e-9 for s, v in n.items() if s not in dep)
        out.append(f"{T:.0f} K: " + ", ".join(f"{s} {1e6*t[0].get(s, 0.):.2f} and {1e6*t[1].get(s, 0.):.2f} (exact {1e6*q:.2f})" for s, q in dep.items()))
    return bool(ok), "umol with element zeros at 0 and with total energies: " + "; ".join(out)

@check("V16-174", "regular alloy A(1-y)B(y) with omega > 2 kT: own common tangent ln(y/(1-y)) + omega (1-2y)/kT = 0 gives the two phases; a deposit whose mean composition lies between them is not single-phase, one outside is; (Ga,In)As, (Zn,Cd)Se, (Ca,Sr)O, one random point")
def _():
    g = _vmatrng(4); out = []; ok = True
    def edge(w):   # w = omega/kT
        a, b = 1e-14, .5-1e-9
        for _ in range(200): m = .5*(a+b); a, b = (m, b) if math.log(m/(1-m)) + w*(1-2*m) < 0 else (a, m)
        return a
    for nm, T, P, om, ys in (("(Ga,In)As", 850., .2, .22, (.2, .8, .03)), ("(Ga,In)As", 850., .2, .17, (.5, .1)), ("(Zn,Cd)Se", 800., .2, .16, (.35, .5, .92)), ("(Ca,Sr)O", 1100., .1, .22, (.4, .6)), ("(Ga,In)As", float(g.uniform(800, 900)), .2, float(g.uniform(.17, .24)), (float(g.uniform(.35, .65)),))):
        a, b, gas, free = _VMATALLOY[nm]; e = edge(om/KB/T)
        for y in ys:
            two = e < y < 1-e; s = (y-e)/(1-2*e); f, lam = _vmatmake(T, P, gas, free(P), [(1e-3*(1-s), {a: 1-e, b: e}, om), (1e-3*s, {a: e, b: 1-e}, om)] if two else [(1e-3, {a: 1-y, b: y}, om)])
            r, n, B = _vmatcvd(T, P, gas, [(a, b, om)], f); F = r.is_single_phase_deposition; good = F is not None and bool(F) == (not two); ok &= good and abs(n.get("ss", 0.)/1e-3-1) < .01; out.append((good, f"{nm} omega {om:.2f} eV {T:.0f} K, gap {e:.3f} to {1-e:.3f}, y = {y:.2f}: single phase {F} (exact {not two})"))
    return bool(ok), f"{sum(not k for k, _ in out)} of {len(out)} flags wrong; " + "; ".join(t for k, t in out if not k)

@check("V16-175", "exact sum over all distributions (independent sites, 48 atoms) for sublattices that share species in a ring, A/B, B/C, C/A: a vacancy or a fourth species that is allowed but absent changes nothing; three seeds each, 600 K; also with random site energies; no extra species as control")
def _():
    import numpy as np, itertools, equipoise as eq
    g = _vmatrng(18); P = [(0, 0, 0), (.5, 0, .3), (0, .5, .6)]; L = np.diag([3., 3., 9.]); out = []; ok = True; T = 600.; n = 16
    def exact(h, c):   # numbers x, y, z of the first species of each sublattice
        Z = U = 0.; X = np.zeros(3)
        for x, y, z in itertools.product(range(n+1), repeat=3):
            if x+n-z != c["Li"] or y+n-x != c["Mn"]: continue
            E = x*h[0]["Li"]+(n-x)*h[0]["Mn"]+y*h[1]["Mn"]+(n-y)*h[1]["Ni"]+z*h[2]["Ni"]+(n-z)*h[2]["Li"]; w = math.comb(n, x)*math.comb(n, y)*math.comb(n, z)*math.exp(-E/KB/T); Z += w; U += w*E; X += w*np.array([x, y, z])/n
        return X/Z, U/Z/n
    h0 = [{"Li": 0., "Mn": .03}, {"Mn": 0., "Ni": .04}, {"Ni": 0., "Li": -.03}]; h1 = [{e: float(g.uniform(-.04, .04)) for e in q} for q in h0]
    for nm, ex, h, c in (("Va allowed", "Va", h0, (16, 16, 16)), ("Co allowed", "Co", h0, (18, 16, 14)), ("Va allowed, random energies", "Va", h1, (16, 16, 16)), ("no extra species", None, h0, (16, 16, 16))):
        c = dict(zip(("Li", "Mn", "Ni"), c)); A = [tuple(q) + ((ex,) if ex else ()) for q in h]; cs = eq.build_cluster_space(_vmatst(L, [(f"s{i}", a[0], P[i]) for i, a in enumerate(A)]), {i: a for i, a in enumerate(A)}, pair_cutoff_angstrom=0.)
        m = eq.fit_cluster_expansion(cs, [(_vmatst(L, [(f"s{i}", e, P[i]) for i, e in enumerate(o)]), sum(h[i].get(e, .07) for i, e in enumerate(o))) for o in itertools.product(*A)], alpha=1e-13); X, U = exact(h, c); t = []
        for s in (0, 1, 3):
            r, why, w = _vmatask(lambda: eq.run_configurational_mc(m, supercell_dims=(4, 4, 1), species_counts=dict(c), temperatures_K=[T], n_equilibration_sweeps=300, n_production_sweeps=1500, seed=s, sro_cutoff_angstrom=0., compute_free_energy=False)); p = r.points[0]
            x = np.array([p.sublattice_occupancies[q][a[0]] for q, a in zip(cs.sublattice_names, A)]); ok &= float(np.abs(x-X).max()) < .06 and abs(p.mean_energy_eV_per_prim-U) < .005; t.append(f"{x[0]:.3f}{' (warning)' if w else ''}")
        out.append(f"{nm}: Li on the first sublattice " + ", ".join(t) + f" (exact {X[0]:.3f})")
    return bool(ok), "; ".join(out)

@check("V16-176", "random alloy (all interactions zero) of fixed composition: the Warren-Cowley value of every shell of different sites is -1/(N-1); an atom is no neighbour of itself; default cell and options, a thin cell of other shape, random composition (a warning, None or NaN ok); 2x2x2 and 3x3x3 cells without such pairs as controls")
def _():
    import equipoise as eq
    g = _vmatrng(19); out = []; ok = True; cs = eq.build_cluster_space(_vmatst([[3.9, 0, 0], [0, 3.9, 0], [0, 0, 3.9]], [("X", "La", (0, 0, 0))]), {"X": ("La", "Sr")}, pair_cutoff_angstrom=4.); m = eq.ClusterExpansionModel.from_orbit_eci(cs, [0.]*len(cs.orbits)); q = int(g.integers(4, 13))
    for dims, na in ((None, 8), ((1, 4, 4), q), ((6, 1, 3), 9), ((2, 2, 2), 4), ((3, 3, 3), 9)):
        N = math.prod(dims or (4, 4, 1)); r, why, w = _vmatask(lambda: eq.run_configurational_mc(m, species_counts={"La": na, "Sr": N-na}, temperatures_K=[1000.], n_production_sweeps=6000, **({"supercell_dims": dims} if dims else {})))
        a = [v for s in r.points[0].warren_cowley_shells[:1] for k, v in s["warren_cowley_alpha"].items() if len({str(x) for x in (k if isinstance(k, tuple) else str(k).replace("_", "-").split("-"))}) > 1]; v = float(a[0]) if a and a[0] is not None else float("nan"); e = -1/(N-1)
        ok &= abs(v-e) < .05 and not (dims == (3, 3, 3) and w) if dims and min(dims) > 1 else abs(v-e) < .05 or v != v or bool(w); out.append(f"{dims or 'default cell'}: {v:+.3f} (exact {e:+.3f}){' (warning)' if w else ''}")
    return bool(ok), "Warren-Cowley value of the first shell " + "; ".join(out)

@check("V16-177", "method = 'lasso' minimises 1/2 <r^2> + alpha sum g |w|, as documented, where g is the number of sites of the cluster when distance_hierarchy_decay = 0; the value of any other set of interactions is an upper bound of the minimum, here of a set that reproduces the noise-free energies (method = 'ridge' with alpha = 1e-13) (a warning about convergence ok); own pair potentials, 26 dilute ternary cells, alpha 1e-7, random potential with alpha 1e-6; concentrated alloys as control (no warning)")
def _():
    import numpy as np, equipoise as eq
    El, S = ("Cu", "Au", "Ag"), [[(1, 0), (0, 1)], [(1, 1), (1, -1)], [(2, 0), (0, 2)]]; out = []; ok = True
    def cell(o): n, m = o.shape; return _vmatst([[3.*n, 0, 0], [0, 3.*m, 0], [0, 0, 12.]], [("X", El[o[i, j]], (i/n, j/m, 0)) for i in range(n) for j in range(m)])
    c = eq.build_cluster_space(_vmatst([[3., 0, 0], [0, 3., 0], [0, 0, 12.]], [("X", "Cu", (0, 0, 0))]), {"X": El}, pair_cutoff_angstrom=6.1)
    for nm, g, hi, al in (("dilute", np.random.default_rng(0), .1, 1e-7), ("dilute, random potential", _vmatrng(24), .1, 1e-6), ("concentrated", np.random.default_rng(0), .9, 1e-7)):
        V = g.normal(0, .04, (3, 3, 3)); V += V.transpose(0, 2, 1); h = g.normal(0, .1, 3); T = []
        for _ in range(26): n = [(3, 3), (4, 3), (4, 4), (5, 3)][g.integers(4)]; x = g.uniform(.03, hi, 2)/2; o = g.choice(3, n, p=[1-x.sum(), *x]); T.append((cell(o), float(h[o].sum() + sum(V[k][o, np.roll(o, d, (0, 1))].sum() for k, D in enumerate(S) for d in D)), o.size))
        fit = lambda **k: eq.fit_cluster_expansion(c, [t[:2] for t in T], distance_hierarchy_decay=0., subtract_composition_reference=False, **k); J = lambda f: .5*float(np.mean([((f.predict_total_energy_eV(s)-e)/n)**2 for s, e, n in T])) + al*float(sum(q.order*abs(x) for q, x in zip(c.orbits, f.multiplicity_weighted_eci_eV)))
        r, why, w = _vmatask(lambda: fit(method="lasso", alpha=al)); a, b = J(r), J(fit(method="ridge", alpha=1e-13)); ok &= a < 1.02*b and not w if hi > .5 else a < 1.02*b or bool(w); out.append(f"{nm}, alpha {al:.0e}: {a/b:.2f} times the bound{' (warning)' if w else ''}")
    return bool(ok), "; ".join(out) + " (exact at most 1.00)"

@check("V16-178", "audit_canonical_swap_detailed_balance(allow_inter_sublattice_swaps=False) on two sublattices with the same two species: all C(4,2) = 6 states of a two-cell crystal, rows sum to 1, p_i W_ij = p_j W_ji, and because each sublattice keeps its composition the states fall into 3 groups without a path between them; own three-cell case; swaps between sublattices allowed (1 group) as control")
def _():
    import equipoise as eq, numpy as np
    from equipoise import cluster_expansion as C
    out = []; ok = True; cs = eq.build_cluster_space(_vmatst([[4., 0, 0], [0, 4., 0], [0, 0, 8.]], [("a", "Fe", (0, 0, 0)), ("b", "Fe", (.5, .5, .5))]), {0: ("Fe", "Al"), 1: ("Fe", "Al")}, pair_cutoff_angstrom=4.1, sublattice_labels={0: "p", 1: "q"}); m = eq.ClusterExpansionModel.from_orbit_eci(cs, [0.]+[.01*(i+1) for i in range(len(cs.orbits)-1)])
    for n, k, inter in ((2, 2, False), (3, 2, False), (2, 2, True)):
        try:
            r = C.audit_canonical_swap_detailed_balance(C.compile_supercell_hamiltonian(m, (n, 1, 1)), {"Fe": 2*n-k, "Al": k}, temperature_K=600., allow_inter_sublattice_swaps=inter); W = np.array(r["transition_matrix"]); q = np.array(r["equilibrium_probabilities"])[:, None]*W; M = np.linalg.matrix_power((W > 1e-15) + np.eye(len(W)), len(W)) > 0; B = len({tuple(x) for x in M}); e = (math.comb(2*n, k), 1 if inter else min(k, n)-max(0, k-n)+1)
            good = (len(W), B) == e and float(np.abs(W.sum(1)-1).max()) < 1e-9 and float(np.abs(q-q.T).max()) < 1e-9; t = f"{len(W)} states in {B} groups (exact {e[0]} in {e[1]})"
        except Exception as x: good, t = False, f"{type(x).__name__}: {str(x)[:60]}"
        ok &= good; out.append(f"{n} cells, swaps between sublattices {'on' if inter else 'off'}: {t}")
    return bool(ok), "; ".join(out)

@check("V16-179", "energy_convention = 'enthalpy_298' with O2: dG = dH - T dS - (n/2) kT ln p, and S(O2) = 205 J/mol K must stay in the reaction whatever is done with the entropies of the solids; all inputs are chosen so that the sign is the same with and without them: "
       "CoO and MnO in Ar and a silver crucible in air do not oxidise, CoO at 900 K in air does; also with O2 (enthalpy 0, no entropy) among the phases (refusal, or a warning about the entropies, ok there)")
def _():
    from equipoise import container_compatibility as c, solid_state_synthesis as q
    g = _vmatrng(7); R = 8.314462e-3; out = []; ok = True
    for lo, hi, n, T, p, O in (("CoO", "Co3O4", 3, 1500., 1e-6, 0), ("MnO", "Mn3O4", 3, 1500., 1e-9, 0), ("CoO", "Co3O4", 3, float(g.uniform(1400, 1600)), float(10**g.uniform(-7, -5.7)), 0), ("CoO", "Co3O4", 3, 900., .21, 0), ("CoO", "Co3O4", 3, 1500., 1e-6, 1)):
        s, d = (_VMATOX[hi][1] - n*_VMATOX[lo][1] + T*.10258 - .5*R*T*math.log(p) - T*x*(_VMATOX[hi][2] - n*_VMATOX[lo][2])/1e3 for x in (0, 1)); assert s*d > 0 and min(abs(s), abs(d)) > 25   # ref: half of S(O2, 298 K) = 205.15 J/(mol K), NIST-JANAF tables
        r, why, w = _vmatask(lambda: c.audit_container_compatibility("Pt", lo, _vmatpool(_vmatox(lo, hi), False) + [q.SynthesisPhaseSpec("O2", {"O": 2.}, 0.)]*O, T, p_o2_bar=p, energy_convention="enthalpy_298")); u = [x for x in w if "unstable" in x and lo in x]
        ok &= (r is not None and bool(u) == (d < 0)) or (O > 0 and (r is None or _vmatsaid(w))); out.append(f"{lo} {T:.0f} K {p:.1g} bar{' with O2 among the phases' if O else ''}: {why or ('called unstable' if u else 'called stable')} (dG of the oxidation {d:+.0f} kJ/mol, {s:+.0f} with S(O2) alone)")
    for T in (900., 1100.):
        d = -31.05 - T*(121.3 - 85.1 - 102.58)/1e3 - .5*R*T*math.log(.21); r = c.audit_container_compatibility("Ag", "BaZrO3", _vmatpool(_vmatox("BaZrO3", "BaO", "ZrO2"), False), T, p_o2_bar=.21, energy_convention="enthalpy_298")
        ok &= r.status != "incompatible" and r.interfacial_attack_meV_per_atom > -20; out.append(f"Ag in air {T:.0f} K: {r.status}, {r.interfacial_attack_meV_per_atom:.0f} meV/atom (dG of 2 Ag + O2/2 = Ag2O {d:+.0f} kJ/mol)")
    return bool(ok), "; ".join(out)

@check("V16-180", "a pool in which the entropy of one phase, the reaction product or the sample, is missing: the energy of the reaction must lie between the value with all entropies and the value of the enthalpies alone (tables of the 298 K values), or a refusal or a warning about the missing entropy must arrive; "
       "BaO and SrO on Al2O3, Li2O on SiO2, random temperature; all entropies given as control")
def _():
    from equipoise import container_compatibility as c
    g = _vmatrng(8); out = []; ok = True
    for ct, s, p, T in (("Al2O3", "BaO", "BaAl2O4", 1500.), ("Al2O3", "SrO", "SrAl2O4", 1300.), ("SiO2_quartz", "Li2O", "Li2SiO3", float(g.uniform(900, 1300)))):
        n = sum(_VMATOX[p][0].values()); h = (_VMATOX[p][1] - _VMATOX[s][1] - _VMATOX[ct][1])/n/.09648533; f = h - T*(_VMATOX[p][2] - _VMATOX[s][2] - _VMATOX[ct][2])/n/96.48533; t = []
        for S, conv in (((s,), "auto"), ((s,), "enthalpy_298"), ((p,), "auto"), (True, "auto")):
            r, why, w = _vmatask(lambda: c.audit_container_compatibility(ct, s, _vmatpool(_vmatox(s, p), S), T, energy_convention=conv)); a = r.interfacial_attack_meV_per_atom if r else float("nan")
            ok &= abs(a-f) < 12 and not _vmatsaid(w) if S is True else (r is None or _vmatsaid(w) or min(f, h)-12 < a < max(f, h)+12); t.append(f"{'all entropies' if S is True else conv + ' without that of ' + (p if S == (s,) else s)}: {why or f'{r.status} {a:.0f}'}{' (warning)' if _vmatsaid(w) else ''}")
        out.append(f"{s} on {ct} {T:.0f} K: " + ", ".join(t) + f" (exact {f:.0f}, enthalpies alone {h:.0f} meV/atom)")
    return bool(ok), "; ".join(out)

@check("V16-181", "every phase given by its enthalpy only, reaction without O2, default energy_convention: dH of the reaction from the 298 K tables, the same at every temperature (refusal, or a warning about the entropies or the convention, ok, because the meaning of the numbers is unknown); "
       "BaO and SrO on Al2O3, Li2O on SiO2; Gibbs energies of formation at T must also stay right (or be refused or warned about) by default; the same numbers with 'enthalpy_298', and with 'gibbs_formation_T' (no such warning there), as controls")
def _():
    from equipoise import container_compatibility as c, solid_state_synthesis as q
    g = _vmatrng(9); out = []; ok = True; E = {"O": 102.575, "Al": 28.3, "Si": 18.81, "Ba": 62.5, "Sr": 55., "Li": 29.12}   # entropy per atom of the elements, J/mol K
    for ct, s, p in (("Al2O3", "BaO", "BaAl2O4"), ("Al2O3", "SrO", "SrAl2O4"), ("SiO2_quartz", "Li2O", "Li2SiO3")):
        n = sum(_VMATOX[p][0].values()); h = (_VMATOX[p][1] - _VMATOX[s][1] - _VMATOX[ct][1])/n/.09648533; t = []; T = float(g.uniform(1000, 1400)); f = h - T*(_VMATOX[p][2] - _VMATOX[s][2] - _VMATOX[ct][2])/n/96.48533
        for T1 in (300., 1200.):
            r, why, w = _vmatask(lambda: c.audit_container_compatibility(ct, s, _vmatpool(_vmatox(s, p), False), T1)); a = r.interfacial_attack_meV_per_atom if r else float("nan"); ok &= abs(a-h) < 12 or r is None or _vmatsaid(w); t.append(why or f"{T1:.0f} K {a:.0f}" + (" (warning)" if _vmatsaid(w) else ""))
        a = c.audit_container_compatibility(ct, s, _vmatpool(_vmatox(s, p), False), T, energy_convention="enthalpy_298").interfacial_attack_meV_per_atom
        G = [q.SynthesisPhaseSpec(k, x, (H - T*(S - sum(E[e]*m for e, m in x.items()))/1e3)/96.48533212) for k, x, H, S in _vmatox(s, p)]; r, why, w = _vmatask(lambda: c.audit_container_compatibility(ct, s, G, T, energy_convention="gibbs_formation_T")); b = r.interfacial_attack_meV_per_atom if r and not _vmatsaid(w) else float("nan")
        r, why, w = _vmatask(lambda: c.audit_container_compatibility(ct, s, G, T)); ok &= abs(a-h) < 12 and abs(b-f) < 12 and (r is None or _vmatsaid(w) or abs(r.interfacial_attack_meV_per_atom-f) < 12); out.append(f"{s} on {ct}: " + ", ".join(t) + f" (exact {h:.0f} meV/atom); 'enthalpy_298' {a:.0f}, 'gibbs_formation_T' {b:.0f} at {T:.0f} K (exact {h:.0f}, {f:.0f})")
    return bool(ok), "; ".join(out)

@check("V16-182", "ideal melt with pure competing crystals, own eutectic by bisection of the two liquidus lines: compute_crystallization_path_window with default options must give that temperature as coprecipitation_temperature_K, also when the melt holds less than 2 % of the second component, "
       "or no temperature if it stopped before (None, NaN or a warning ok); Ge-In, Si-Sn, a random composition, and Ge as an ideal alloy of two identical halves, which must behave like the pure crystal; 5 % In as control")
def _():
    from equipoise import melt_growth as m
    D = {"Ge": (1211., .38), "In": (429.7, .034), "Si": (1687., .5204), "Sn": (505.1, .0728)}; X = lambda n, T: math.exp(-D[n][1]/KB*(1/T - 1/D[n][0])); out = []; ok = True   # ideal solubility of the pure crystal
    for a, b, x, al in (("Ge", "In", .05, 0), ("Ge", "In", .01, 0), ("Ge", "In", .002, 0), ("Si", "Sn", .015, 0), ("Si", "Sn", float(_vmatrng(5).uniform(.003, .017)), 0), ("Ge", "In", .01, 1)):
        lo, hi = 300., D[b][0]; A = (a+"1", a+"2") if al else (a,)
        for _ in range(100): t = .5*(lo+hi); lo, hi = (t, hi) if X(a, t) + X(b, t) < 1 else (lo, t)
        L = m.CalphadLiquidModel([m.LiquidEndmemberSpec(n, {n: 1.}, *D[a if n in A else b], 0.) for n in (*A, b)]); S = [m.SolidSolutionPhaseSpec("ss", m.SublatticePartitionSpec("s", 1., A, {q: q for q in A}, {q: 0. for q in A}, {}), {}) if al else m.SolidPhaseSpec(a+"_s", {a: 1.}, 0., is_target=True), m.SolidPhaseSpec(b+"_s", {b: 1.}, 0.)]
        r, why, w = _vmatask(lambda: m.compute_crystallization_path_window(L, S, {**({A[0]: .3*(1-x), A[1]: .7*(1-x)} if al else {a: 1-x}), b: x}, t_min_K=300.)); t = r.coprecipitation_temperature_K if r else None; good = t is not None and abs(t-lo) < 2 and r.coprecipitating_phase == b+"_s"
        ok &= good and (x < .02 or not w) or (x < .02 and (t is None or t != t or bool(w))); out.append(f"{a}{' alloy' if al else ''} with {100*x:.2g} % {b}: {'none' if t is None else f'{t:.1f} K'}, phase {r.coprecipitating_phase if r else why} (exact {lo:.1f} K, {b}_s){' with a warning' if w else ''}")
    return bool(ok), "; ".join(out)

@check("V16-183", "a mixed sublattice with more sites than the crystal has cations is a wrong input: the ValueError that names the sublattice must arrive (any ValueError ok), whatever the crystal; 3 (Y,Eu) sites in YAlO3, 2 (Mg,Fe) sites in MgO; Y2O3 with its 2 sites as control")
def _():
    from equipoise import melt_growth as m
    E = m.LiquidEndmemberSpec; out = []; ok = True
    rows = {"Y2O3": E("Y2O3", {"Y": 2., "O": 3.}, 2712., 1.), "Eu2O3": E("Eu2O3", {"Eu": 2., "O": 3.}, 2623., 1.), "Al2O3": E("Al2O3", {"Al": 2., "O": 3.}, 2327., 1.15), "MgO": E("MgO", {"Mg": 1., "O": 1.}, 3125., .8), "FeO": E("FeO", {"Fe": 1., "O": 1.}, 1650., .25), "PbO": E("PbO", {"Pb": 1., "O": 1.}, 1160., .27)}
    for nm, comp, mult, (a, b), (la, lb), melt, bad in (("YAlO3", {"Y": 1., "Al": 1., "O": 3.}, 3., ("Y", "Eu"), ("Y2O3", "Eu2O3"), {"Y2O3": .5, "Eu2O3": .01, "Al2O3": .5}, True), ("MgO", {"Mg": 1., "O": 1.}, 2., ("Mg", "Fe"), ("MgO", "FeO"), {"MgO": .3, "FeO": .05, "PbO": .65}, True),
                                                        ("Y2O3", {"Y": 2., "O": 3.}, 2., ("Y", "Eu"), ("Y2O3", "Eu2O3"), {"Y2O3": .3, "Eu2O3": .03, "PbO": .67}, False)):
        try: m.simulate_flux_evaporation_and_cooling(m.CalphadLiquidModel([rows[k] for k in melt]), m.SolidPhaseSpec(nm+"_s", comp, 0. if not bad else -1.), melt, [2000., 1900.], sublattice=m.SublatticePartitionSpec("A", mult, (a, b), {a: la, b: lb}, {a: 0., b: 0.})); e = None
        except Exception as x: e = x
        ok &= isinstance(e, ValueError) if bad else e is None; out.append(f"{nm} with {mult:.0f} mixed sites: " + ("accepted" if e is None else f"{type(e).__name__} ({str(e)[:80]})"))
    return ok, "; ".join(out)

@check("V16-184", "U = 0: own Bloch states with the 8 twists of the documented grid, Wick product <D+_ij D_kl> = <G_ik G_jl + G_il G_jk> with the images that the bonds really connect; the same ring written with 1, 2 or 4 sites per cell must give the same numbers, at U = 400 meV too; dimerised ring, 3-site ring in one cell, random hopping and filling")
def _():
    import numpy as np, equipoise as eq
    from equipoise import tpq as t
    g = _vmatrng(13); out = []; ok = True; T = 200.; kT = T*KB*1e3
    def ring(L, m, ts):   # sites 0..L-1, m per cell, hopping ts[i % len(ts)] between i and i+1
        B = {(0, 0, 0): np.zeros((m, m), complex)}
        for i in range(m):
            for q, a, b in (((int(i == m-1), 0, 0), i, (i+1) % m), ((-int(i == m-1), 0, 0), (i+1) % m, i)): B.setdefault(q, np.zeros((m, m), complex))[a, b] -= ts[i % len(ts)]
        return eq.WannierTightBinding(num_wann=m, r_vectors=np.array(list(B)), ndegen=np.ones(len(B), int), h_r_meV=np.array(list(B.values())), orbital_site_indices=list(range(m)), orbital_labels=["s"]*m)
    def run(L, m, ts, n, U, Q): r = t.run_twist_averaged_fermion_thermodynamics(ring(L, m, ts), temperatures_K=[T], shape=(L//m,), n_twist_grid=8, target_density=n*m, hubbard_u=U, pair_probe_quads=[tuple(x % L for x in q) for q in Q]); return [float(x) for x in r.pair_singlet_raw[0]]
    def exact(L, ts, n, Q):   # Q holds true positions; phase exp(i phi) per turn around the ring
        E = []
        for p in 2*np.pi*(np.arange(8)+.5)/8:
            h = np.zeros((L, L), complex)
            for i in range(L): z = -ts[i % len(ts)]*(np.exp(1j*p) if i == L-1 else 1); h[i, (i+1) % L] += z; h[(i+1) % L, i] += np.conj(z)
            E.append((p, *np.linalg.eigh(h)))
        lo, hi = -1e3, 1e3; f = lambda e, mu: 1/(1+np.exp(np.clip((e-mu)/kT, -500, 500)))
        for _ in range(80): mu = .5*(lo+hi); lo, hi = (lo, mu) if 2*sum(f(e, mu).sum() for _, e, _ in E)/8/L > n else (mu, hi)
        G = lambda p, e, v, a, b: np.sum(f(e, mu)*v[a % L].conj()*v[b % L])*np.exp(1j*p*(b//L - a//L)); return [float(np.mean([(G(*w, i, k)*G(*w, j, l) + G(*w, i, l)*G(*w, j, k)).real for w in E])) for i, j, k, l in Q]
    Q4 = [(0, -1, 1, 2), (0, 1, 2, 3), (0, -1, 0, -1)]; t2, n2 = float(g.uniform(30, 90)), float(g.uniform(.6, .9))
    for nm, L, ts, n, Q, M in (("uniform ring", 4, (100.,), .8, Q4, (1, 2, 4)), (f"hoppings 100, {t2:.0f}, n {n2:.2f}", 4, (100., t2), n2, Q4, (2, 4)), ("3-site ring", 3, (100.,), .8, [(0, -1, 0, 1), (0, 1, 1, 2)], (1, 3))):
        e = exact(L, ts, n, Q); R = {m: run(L, m, ts, n, 0., Q) for m in M}; ok &= all(abs(x-y) < 1e-4 for r in R.values() for x, y in zip(r, e)); out.append(f"{nm}, bond({0},{L-1})_({Q[0][2]},{Q[0][3]}): " + ", ".join(f"{m} per cell {r[0]:+.5f}" for m, r in R.items()) + f" (exact {e[0]:+.5f})")
    a, b = (run(4, m, (100.,), .8, 400., Q4) for m in (1, 2)); ok &= all(abs(x-y) < 1e-4 for x, y in zip(a, b)); return bool(ok), "; ".join(out) + f"; U = 400: {a[0]:+.5f} and {b[0]:+.5f} with 1 and 2 per cell"

@check("V16-185", "ensemble 'canonical_n' holds an integer number of electrons: a target of 2.5 or 3.3 must be refused or give a warning (a result with <N> = target is also right); 'fixed_sector' with 1 + 1 electrons and a target of 3 must not report 3; own Hubbard chain and 2x2 ring; target 2 as control")
def _():
    from equipoise import tpq as t
    from equipoise.lattice_graph import FermionGraphModel as F
    g = _vmatrng(14); out = []; ok = True
    for nm, H in (("chain", [(0, 1, 100.), (1, 2, 100.), (2, 3, 100.)]), ("ring", [(0, 1, 100.), (1, 2, 100.), (2, 3, 100.), (3, 0, 100.)])):
        for ens, n in (("canonical_n", 2.5), ("canonical_n", 3.3), ("canonical_n", float(g.uniform(1.2, 1.8))), ("fixed_sector", 3.), ("canonical_n", 2.), ("fixed_sector", 2.)):
            r, why, w = _vmatask(lambda: t.run_fermion_ftlm_thermodynamics(F(4, hoppings=H, U=400., n_up=1, n_down=1), [300.], ensemble=ens, target_n_elec=n)); N, G = (float(r.mean_electron_count[0]), float(r.n_elec_target)) if r else (float("nan"),)*2
            ok &= (abs(N-2) < 1e-6 and abs(G-2) < 1e-6 and not w) if n == 2. else (r is None or bool(w) or abs(N-(n if ens[0] == "c" else G)) < 1e-6); out.append(f"{nm} {ens} target {n:.2f}: " + (f"<N> = {N:.3f}, reported target {G:.2f}{' (warning)' if w else ''}" if r else "refused"))
    return bool(ok), "; ".join(out)

@check("V16-186", "PDOS files of projwfc.x with kresolveddos: the first column is the k index, the second the energy; DOS at E_F (d shell and total) and occupied d weight = mean over the k points, all three of which hold the same Gaussians (twice the mean without spin polarisation, because every k point then holds one spin only), or a refusal, or a warning; E_F = 2 lies among the k indices; the same files without k as controls (no warning)")
def _():
    import tempfile
    from equipoise import abinitio as ab
    g = _vmatrng(16); out = []; ok = True
    for kres, ef, pol in ((True, 2., 1), (True, 6.3, 1), (True, float(g.uniform(1.2, 2.8)), 1), (True, 6.3, 0), (False, 6.3, 1), (False, 6.3, 0)):
        with tempfile.TemporaryDirectory() as d:
            f, o = _vmatpdos(d, kres, ef, (5.8, 7.), .8); pol or _vmatpdos1(d, kres, (5.8, 7.), .8); r, why, w = _vmatask(lambda: ab.parse_qe_projwfc_output("     JOB DONE.\n", pdos_dir=d, fermi_energy_eV=ef))
        D, O = f(ef, 5.8)+f(ef, 7.), o(ef, 5.8)+o(ef, 7.); q = r["pdos_by_element_shell"].get("Fe_d", {}) if r else {}; a, b = q.get("ldos_at_ef"), q.get("occupied_weight"); tot = r["total_dos_at_ef"] if r else None; good = None not in (a, b, tot) and max(abs(a-D), abs(tot-D)) < .01*D+1e-3 and abs(b-O) < .02*O+5e-3
        ok &= good and not w if not kres else good or r is None or bool(w); q = [x if x is None else round(x, 3) for x in (a, tot, b)]; out.append(f"{'k-resolved' if kres else 'plain'}{'' if pol else ', no spin polarisation'}, E_F = {ef:.2f} eV: " + ("refused" if r is None else f"d DOS {q[0]}, total {q[1]} (exact {D:.3f}), occupied {q[2]} (exact {O:.3f}){' (warning)' if w else ''}"))
    return bool(ok), "; ".join(out)

@check("V16-187", "run with fixed magnetisation: pw.x prints one Fermi energy per spin, so DOS at E_F = up(E_F up) + down(E_F down), d shell and total, and the same for the occupied weight, from the Gaussians that were written (refusal or warning ok); own splittings and a random one; equal Fermi energies, and an ordinary run with one Fermi energy, as controls")
def _():
    import tempfile
    from equipoise import abinitio as ab
    g = _vmatrng(17); out = []; ok = True
    for u, v in ((7., 5.6), (5.1, 6.4), (7.2, float(g.uniform(4.5, 5.5))), (6.3, 6.3), (6.1, None)):
        pw = f"\n     the spin up/dw Fermi energies are {u:10.4f}{v:10.4f} ev\n\n     JOB DONE.\n" if v else f"\n     the Fermi energy is {u:10.4f} ev\n\n     JOB DONE.\n"; v, one = v or u, v is None
        with tempfile.TemporaryDirectory() as d:
            f, o = _vmatpdos(d, False, 0., (5.8, 7.), .6); r, why, w = _vmatask(lambda: ab.parse_qe_projwfc_output("     JOB DONE.\n", pdos_dir=d, pw_out_text_or_path=pw))
        D, O = f(u, 5.8)+f(v, 7.), o(u, 5.8)+o(v, 7.); q = r["pdos_by_element_shell"].get("Fe_d", {}) if r else {}; a, b = (q.get(k) for k in ("ldos_at_ef", "occupied_weight")); tot = r["total_dos_at_ef"] if r else None; good = None not in (a, b, tot) and max(abs(a-D), abs(tot-D)) < .02*D+2e-3 and abs(b-O) < .02*O+5e-3
        ok &= good and not (one and w) if u == v else good or r is None or bool(w); out.append(f"E_F {u:.1f}{'' if one else f'/{v:.1f}'} eV: " + ("refused" if r is None else f"DOS {a if a is None else round(a, 3)}, total {tot if tot is None else round(tot, 3)} (exact {D:.3f}), occupied {b if b is None else round(b, 3)} (exact {O:.3f}){' (warning)' if w else ''}"))
    return bool(ok), "; ".join(out)

@check("V16-188", "energies A/2 Q^2 + B/4 Q^4 with B = +5 meV, a continuous transition, plus noise of 0.05 meV: at most 10 % of the points may be called first-order (a warning that names the noise or the uncertainty ok), because the fit itself shows the scatter; probes 0.1-0.4 and 0.08-0.4; "
       "a real first-order system, B = -10 and C = 12 meV with noise 0.0005 meV and a minimum at Q > 0 that is lowest while A > 0, as control: at least 90 %, without that warning")
def _():
    from equipoise import phase_stability as p
    out = []; ok = True; R = random.Random(f"{os.environ.get('AUDIT_SEED', '16')}-20")
    for nm, A, B, C, Q, s, Ps in (("continuous, 4 probes", lambda P: 4-.5*P, 5., 0., (.1, .2, .3, .4), .05, (2., 4., 6., 10., 12.)), ("continuous, 5 probes", lambda P: 3-.5*P, 5., 0., (.08, .16, .24, .32, .4), .05, (2., 4., 5., 8., 10.)), ("first-order", lambda P: .9-.1*P, -10., 12., (.1, .2, .3, .4, .5), .0005, (1., 3., 5., 7.))):
        n = f = 0
        for _ in range(120):
            r = p.fit_landau_soft_mode_pressure({P: {q: .5*A(P)*q*q + .25*B*q**4 + C/6*q**6 + R.gauss(0, s) for q in Q} for P in Ps}); said = any(x in " ".join(r.warnings).lower() for x in ("noise", "uncertain", "scatter", "error bar")); n += len(Ps); f += sum(bool(x.is_first_order) and not said for x in r.points)
        ok &= f/n < .1 if B > 0 else f/n > .9; out.append(f"{nm}: {f} of {n} points called first-order")
    return bool(ok), "; ".join(out)

@check("V16-189", "at P = 0 the enthalpy is the energy, so bulk modulus, its pressure derivative and volume of the host entry do not matter: dE = E(defect) - 16 E(host) + mu(Na) - mu(K) = 0.2 eV by construction, own second host and a random energy; identical host as control; at P = 5 GPa two different bulk moduli must still be refused or give a warning")
def _():
    from equipoise import phase_stability as p
    g = _vmatrng(21); out = []; ok = True
    for (a, x, c), (Eh, Es), de in ((("Na", "Cl", "K"), (-4.26, -4.53), .2), (("Mg", "O", "Ca"), (-6.23, -6.58), float(g.uniform(.1, .6)))):
        E = lambda n, k, e, v=None, **q: p.PhaseThermodynamicEntry(n, k, e, volume_angstrom3_per_fu=v, **q); H = a+x; H0 = E(H, {a: 1, x: 1}, Eh, 44.8, bulk_modulus_GPa=24.); pool = [H0, E(a, {a: 1}, 0., 39.), E(x, {x: 1}, 0., 30.), E(c, {c: 1}, 0., 75.), E(c+x, {c: 1, x: 1}, Es, 62.)]; sub = E("s", {a: 15, c: 1, x: 16}, 16*Eh + (Es-Eh) + de, 735., bulk_modulus_GPa=24.)
        for nm, h in (("same entry", H0), ("other bulk modulus", E(H, {a: 1, x: 1}, Eh, 44.8, bulk_modulus_GPa=25.)), ("no volume", E(H, {a: 1, x: 1}, Eh)), ("other pressure derivative of the bulk modulus", E(H, {a: 1, x: 1}, Eh, 44.8, bulk_modulus_GPa=24., bulk_modulus_prime=5.))):
            r, why, w = _vmatask(lambda: p.estimate_dilute_substitution_solubility(pool, h, sub, site_multiplicity_per_host_fu=1, temperatures_K=[1000.], host_formula_units_per_entry=16, pressure_GPa=0.)); v = float(r.marginal_enthalpy_eV_per_substituent) if r else float("nan"); ok &= abs(v-de) < 1e-6; out.append(f"{H}:{c}, {nm}: " + (f"{v:.4f}" if r else "refused") + f" (exact {de:.4f} eV)")
        r, why, w = _vmatask(lambda: p.estimate_dilute_substitution_solubility(pool, E(H, {a: 1, x: 1}, Eh, 44.8, bulk_modulus_GPa=60.), sub, site_multiplicity_per_host_fu=1, temperatures_K=[1000.], host_formula_units_per_entry=16, pressure_GPa=5.)); ok &= r is None or bool(w); out.append(f"{H} at 5 GPa, bulk modulus 24 or 60: " + ("refused" if r is None else "warning" if w else "accepted"))
    return bool(ok), "; ".join(out)

# ==================== V16-190 to V16-220: SSE, classical Monte Carlo, spin waves, analytic continuation, ED-DMFT

def _vmatown(w, ctl):
    """the warnings that the control case does not give as well (numbers ignored): an alarm that always rings says nothing"""
    import re
    f = lambda x: re.sub(r"[-+]?\d[\d.]*(e[-+]?\d+)?", "#", str(x)); c = {f(x) for x in ctl}; return [x for x in w if f(x) not in c]

_VMATK, _VMATB = KB*1e3, .05788381806   # meV/K, meV/T

@check("V16-190", "default analytic continuation (maxent, no error declared, exact Matsubara data): A(w) of converged DMFT solutions against an own exact diagonalisation of the returned impurity and Bethe-lattice Dyson equation, and continue_maxent on two known spectra; a converged maximum entropy solution stays below 0.05; one more random coupling; data with a declared error of 1e-3 as control")
def _():
    import numpy as np, equipoise as eq
    from equipoise import analytic_continuation as a
    g = _vmatrng(36); ur = float(g.uniform(6., 9.)); out = []; ok = True
    for U, t, T, ig in ((6., 1., 1.5, "metallic"), (1000., 100., 100., "insulating"), (ur*200, 200., 300., "insulating")):
        r = _vmatask(lambda: eq.run_ed_dmft(U_meV=U, t_meV=t, temperature_K=T, n_bath=3, max_iter=200, initial_guess=ig))[0]; q, why, w = _vmatask(lambda: a.dmft_real_frequency_spectrum(r, eta_broadening_meV=.16*t)); z = q.omegas_meV+.16j*t; ex = -_vmatbethe(z+r.mu_meV-_VmatImp(U, 0., r.mu_meV, r.bath_energies_meV, r.bath_hybridizations_meV, _VMATK*T).S(z), 2*t).imag/np.pi; e = _vmatL1(q.spectral_A_loc_dyson_per_meV, ex); ok &= bool(r.converged) and e < .08; out.append(f"DMFT U = {U:.0f}, t = {t:.0f} meV, {T:g} K: {e:.3f}")
    om = np.linspace(-8, 8, 241); wn = np.pi*_VMATK*1.5*(2*np.arange(64)+1)
    for nm, m0, P, lim, sig in (("two unequal bands", 9., (("s", .7, -2., .6), ("s", .3, 3.5, .6)), .06, None), ("two equal bands", 9., (("s", .5, -3., .5), ("s", .5, 3., .5)), .06, None), ("semicircle, error 1e-3", 1., (("s", 1., 0, 2.),), .2, 1e-3)):
        x, r, G = _vmatspec1(P); q = _vmatask(lambda: a.continue_maxent(wn, m0*G(1j*wn), om, norm_m0=m0, eta_retarded_meV=.1, **({"sigma_err": np.full(64, sig)} if sig else {})))[0]; e = _vmatL1(-q.retarded_function.imag, -m0*G(om+.1j).imag); ok &= e < lim; out.append(f"{nm}: {e:.3f}")
    return bool(ok), "relative distance to the exact spectrum: " + "; ".join(out) + " (limit 0.08 for DMFT, 0.06 for the bands)"

@check("V16-191", "Pade with noise that is not declared: the same data in another energy unit must give the same spectrum (exact scaling law), and with project_noisy the result must stay within 0.25 of the exact spectrum or say that it is unreliable; noise 1e-3 and 1e-4, units 1, 30 and random, 5 noise samples; exact data as control; a FLEX self-energy with a relative noise of 1e-7 (rounding of a converged solution) must not be changed by a projection: Im Sigma within 0.05 of the exact one")
def _():
    import numpy as np
    from equipoise import analytic_continuation as a
    g = _vmatrng(37); ur = float(10**g.uniform(1.5, 3)); P = (("s", .55, -1.2, 1.), ("s", .45, 1.6, 1.4)); x, r, G = _vmatspec1(P, 8., 16001); N, eta = 40, .1; om = np.linspace(-5, 5, 201); wn = np.pi*.06*(2*np.arange(N)+1); d0 = G(1j*wn); ex = -G(om+1j*eta).imag/np.pi; out = []; ok = True
    for ns in (1e-3, 1e-4, 0.):
        E = {}; Y = {}; S = {}
        for u in (1., 30., ur):
            for k in range(5):
                z = np.random.default_rng([37, k]); d = d0 + ns*(z.normal(size=N)+1j*z.normal(size=N)); q, why, w = _vmatask(lambda: a.continue_matsubara(wn*u, d/u, om*u, method="pade", statistics="fermionic", eta_meV=eta*u, norm_m0=1., project_noisy=True)); Y[u, k] = q.spectral_density*u; E[u, k] = _vmatL1(Y[u, k], ex); S[u, k] = _vmatsaidA(q, w)
        bad = sum(E[k] > (.25 if ns else .02) and not S[k] for k in E); dif = max(_vmatL1(Y[u, k], Y[1., k]) for u, k in Y); ok &= bad == 0 and dif < .02; out.append(f"noise {ns:g}: distance " + ", ".join(f"{np.median([E[u, k] for k in range(5)]):.3f} (unit {u:.3g})" for u in (1., 30., ur)) + f", {bad} of 15 wrong without a warning, unit changes the spectrum by up to {dif:.3f}")
    import dataclasses, equipoise as eq
    v = np.linspace(-4000, 4000, 8001); S = lambda z: sum((a*np.exp(-.5*((v-c)/s)**2)/s/(2*math.pi)**.5/(z[:, None]-v)).sum(1) for a, c, s in ((2e4, -500., 200.), (3e4, 700., 250.))); f = _vmatflex(50., 15., 1., 2, 64)[1]; W = np.asarray(f.state.grid.omegas); o = np.linspace(-1100, 1100, 111); E = []
    for k in range(3): z = np.random.default_rng([371, k]); y = S(1j*W)*(1+1e-7*(z.normal(size=W.size)+1j*z.normal(size=W.size))); q = _vmatask(lambda: eq.flex_real_frequency_arpes(dataclasses.replace(f, sigma=np.broadcast_to(y.reshape(-1, 1, 1, 1, 1), f.sigma.shape).copy()), omegas_meV=o, eta_broadening_meV=25., k_grid_indices=[(0, 0)]))[0]; E.append(_vmatL1(q.sigma_retarded_meV[0, :, 0, 0].imag, S(o+25j).imag))
    ok &= max(E) < .05; out.append(f"FLEX self-energy, relative noise 1e-7: {max(E):.3f}")
    return bool(ok), "; ".join(out)

@check("V16-192", "susceptibility chi0/(1 - U chi0) from an own Lindhard sum for a triangular band of 540 meV: position of the main peak and distance after broadening by 20 meV, default frequency window; Stoner factors 0.8, 0.9 and random; the user gave no window, so the program must choose one that holds the band; all energies three times larger as well (band 1620 meV), because a fixed window is no answer; factor 0 as control")
def _():
    import numpy as np
    from equipoise import analytic_continuation as a
    g = _vmatrng(39); t, kT, mu, nk, q = 60., 12., 30., 48, (2*np.pi/3, 4*np.pi/3); k = 2*np.pi*(np.arange(nk)+.5)/nk; X, Y = np.meshgrid(k, k, indexing="ij"); e = lambda x, y: -2*t*(np.cos(x)+np.cos(y)+np.cos(x-y))-mu
    e1, e2 = e(X, Y).ravel(), e(X+q[0], Y+q[1]).ravel(); f = lambda x: 1/(np.exp(np.clip(x/kT, -600, 600))+1); d = e2-e1; n = f(e1)-f(e2); m = abs(d) > 1e-9; st = float((f(e1[~m])*(1-f(e1[~m]))).sum())/kT/nk**2; b = lambda z: np.array([(n[m]/(d[m]-v)).sum() + (st*nk**2 if v == 0 else 0) for v in z])/nk**2
    wm = 2*np.pi*kT*np.arange(40); c = b(1j*wm).real; w = np.linspace(0, 1300, 261); cr = b(w+20j); out = []; ok = True
    for s, u in ((.8, 1.), (.9, 1.), (float(g.uniform(.82, .95)), 3.), (0., 1.), (0., 3.)):   # u: factor for all energies
        U = s/c[0]; ex = (cr/(1-U*cr)).imag; r, why, wl = _vmatask(lambda: a.continue_dynamic_susceptibility((c/(1-U*c)/u).astype(complex)[:, None, None, None, None], matsubara_omegas_meV=wm*u, q_indices=[(0, 0)])); o = r.omegas_meV/u; y = u*u* np.array([(r.relaxation_density[0]*np.gradient(o)*o/(o-v-20j)).sum() for v in w]).imag; L = _vmatL1(y, ex); pk, pe = float(w[np.argmax(y)]), float(w[np.argmax(ex)])
        said = _vmatsaidA(r, wl); ok &= L < .35 and abs(pk-pe) < 40+.3*pe; out.append(f"factor {s:.2f}{f', energies x {u:g}' if u > 1 else ''}: window {o[-1]*u:.0f} meV, peak at {pk*u:.0f} (exact {pe*u:.0f}) meV, distance {L:.2f}{' (warning)' if said else ''}")
    return bool(ok), "; ".join(out)

@check("V16-193", "the DC conductivity and the density of states need the whole Brillouin zone: with k_grid_indices = a path they must be left out (None, NaN), or equal those of the full mesh within 10 %, or come with a warning that the full mesh does not give; two paths and a random one on a square lattice; full mesh as control, isotropic")
def _():
    import numpy as np
    g = _vmatrng(41); w, f = _vmatflex(200., 25., .85, 8, 32, tol=1e-6, max_iter=200); om = np.linspace(-1000, 1000, 201); L = np.diag([3.85, 3.85, 12.5]); run = lambda **k: _vmatask(lambda: f.real_frequency_arpes(omegas_meV=om, eta_broadening_meV=30., compute_optical_conductivity=True, optical_omegas_meV=[0.], wtb=w, lattice_vectors_A=L, **k)); full, why, ctl = run(); ref = np.asarray(full.dc_conductivity, float); D = np.asarray(full.dos_total_per_meV_per_spin); i = int(g.integers(1, 4)); out = []; ok = bool(np.all(ref > 0)) and abs(ref[0]/ref[1]-1) < .02
    for nm, K in (("X-M path", [(j, 0) for j in range(5)]+[(4, j) for j in range(5)]), ("diagonal", [(j, j) for j in range(5)]), (f"line k_y = {i}", [(j, i) for j in range(8)])):
        r, why, wl = run(k_grid_indices=K); arr = lambda n: None if r is None or getattr(r, n) is None else np.asarray(getattr(r, n), float); c, d = arr("dc_conductivity"), arr("dos_total_per_meV_per_spin"); s = bool(_vmatown(wl, ctl)); no = lambda v: v is None or bool(np.any(np.isnan(v)))
        ok &= s or ((no(c) or bool(np.all(np.abs(c/ref-1) < .1))) and (no(d) or _vmatL1(d, D) < .1)); out.append(f"{nm}: " + ("no conductivity" if no(c) else f"{c[0]:.0f}, {c[1]:.0f}") + (", no density of states" if no(d) else f", density of states off by {_vmatL1(d, D):.2f}") + (" (warning)" if s else ""))
    return bool(ok), "; ".join(out) + f" (full mesh {ref[0]:.0f}, {ref[1]:.0f} S/cm)"

@check("V16-194", "the DC conductivity contains -df/dw, which is 3.5 kT wide: an output grid coarser than kT must give the value of the fine grid (step kT/3), or None, NaN, or a warning that the fine grid does not give; kT = 3 meV and a random one, steps 20 and 25 meV; step kT/2 as control")
def _():
    import numpy as np
    out = []; ok = True; L = np.diag([3.85, 3.85, 12.5])
    for kT in (3., float(_vmatrng(42).uniform(2., 5.))):
        w, f = _vmatflex(1., kT, .85, 8, 16, tol=1e-6, max_iter=50); run = lambda st: _vmatask(lambda: f.real_frequency_arpes(omegas_meV=np.arange(-400, 400+st/2, st), eta_broadening_meV=30., compute_optical_conductivity=True, optical_omegas_meV=[0.], wtb=w, lattice_vectors_A=L)); fine, why, ctl = run(kT/3); ref = float(fine.dc_conductivity[0]); ok &= ref > 0; t = []
        for st in (20., 25., kT/2):
            r, why, wl = run(st); c = float("nan") if r is None or r.dc_conductivity is None else float(r.dc_conductivity[0]); s = bool(_vmatown(wl, ctl)); ok &= abs(c/ref-1) < .07 or (st > kT and (c != c or s)); t.append(f"{c:.0f} (step {st:g}){' (warning)' if s else ''}")
        out.append(f"kT = {kT:g} meV: " + ", ".join(t) + f"; fine grid {ref:.0f}")
    return bool(ok), "; ".join(out)

@check("V16-195", "noise that is not declared: MaxEnt with default options then fits it as signal; the misfit shows it (chi2 per point far above 1), so there must be a warning unless the spectrum is within 0.2 of the exact one; noise 1e-3 and 1e-2, own two spectra, one random; controls, right and without that warning: exact data, and the same noise with sigma_err declared")
def _():
    import numpy as np
    from equipoise import analytic_continuation as a
    g = _vmatrng(44); N = 48; wn = np.pi*.05*(2*np.arange(N)+1); om = np.linspace(-5, 5, 201); out = []; ok = True; ctl = []; c = float(g.uniform(1.4, 2.2)); G3 = (("g", .35, -1.6, .4), ("g", .25, 0, .2), ("g", .4, 1.9, .6))
    for nm, P, ns, dec in (("three Gaussians, exact", G3, 0., False), ("three Gaussians, declared", G3, 1e-3, True), ("three Gaussians", G3, 1e-3, False), ("three Gaussians", G3, 1e-2, False), (f"two semicircles, {c:.2f}", (("s", .5, -1.5, .8), ("s", .5, c, .6)), 3e-3, False)):
        x, r, G = _vmatspec1(P, 8., 16001); z = np.random.default_rng([44, int(1e5*ns)]); d = G(1j*wn) + ns*(z.normal(size=N)+1j*z.normal(size=N)); q, why, w = _vmatask(lambda: a.continue_maxent(wn, d, om, norm_m0=1., eta_retarded_meV=.1, **({"sigma_err": np.full(N, ns)} if dec else {}))); e = _vmatL1(-q.retarded_function.imag/np.pi, -G(om+.1j).imag/np.pi); con = dec or ns == 0; new = [] if con else _vmatown(w, ctl); ctl += w if con else []; ok &= e < .2 or bool(new); out.append(f"{nm}, noise {ns:g}: {e:.2f}{' (warning)' if new else ''}")
    return bool(ok), "relative distance " + "; ".join(out)

@check("V16-196", "one error bar for all points can be given as a number, a list of one number, one number per frequency or per real and imaginary part (the lengths that the error text of MaxEnt names): these are the same statement and must give the same spectrum, for Pade, MaxEnt and Nevanlinna; a clear refusal of 2N numbers is right as well; noise 1e-3 and 1e-2 in energy units of 1 and 100; a full array twice as control")
def _():
    import numpy as np
    from equipoise import analytic_continuation as a
    P = (("s", .55, -1.2, 1.), ("s", .45, 1.6, 1.4)); x, r, G = _vmatspec1(P, 8., 16001); N, eta = 32, .1; om = np.linspace(-5, 5, 101); wn = np.pi*.06*(2*np.arange(N)+1); d0 = G(1j*wn); out = []; ok = True
    for ns, u in ((1e-3, 100.), (1e-2, 1.)):
        z = np.random.default_rng([53]); d = d0 + ns*(z.normal(size=N)+1j*z.normal(size=N))
        for m in ("pade", "maxent", "nevanlinna"):
            f = lambda s: _vmatask(lambda: a.continue_matsubara(wn*u, d/u, om*u, method=m, eta_meV=eta*u, norm_m0=1., sigma_err=s)); A = f(np.full(N, ns/u))[0]; t = [f"{m}, noise {ns:g}, unit {u:g}:"]
            for nm, s in (("number", ns/u), ("list of one", [ns/u]), ("2N numbers", np.full(2*N, ns/u)), ("array", np.full(N, ns/u))):
                q, why, w = f(s); e = float("nan") if q is None else _vmatL1(q.spectral_density, A.spectral_density); ok &= e < 1e-3 or (nm[0] == '2' and 'sigma_err' in why); t.append(f"{nm} " + (why[:70] if q is None else f"{e:.3f}"))
            out.append(" ".join(t))
    return bool(ok), "relative difference to the result with the full array: " + "; ".join(out)

@check("V16-197", "Pade: the value of A(w) at |w| < 1 cannot depend on how far the output grid reaches, because the continued function is one and the same; windows 1, 3 and 12, noise 1e-4, 6 noise samples, own insulator and random metal; exact data as control")
def _():
    import numpy as np
    from equipoise import analytic_continuation as a
    g = _vmatrng(38); s = float(g.uniform(.15, .4)); N = 64; wn = np.pi*.04*(2*np.arange(N)+1); sel = np.linspace(-1, 1, 41); out = []; ok = True
    for nm, P in (("insulator", (("s", .45, -1.8, .8), ("s", .45, 1.8, .8), ("s", .1, 3.6, .5))), (f"metal, peak width {s:.2f}", (("s", .35, -2., .9), ("s", .3, 0, s), ("s", .35, 2., .9)))):
        x, r, G = _vmatspec1(P, 8., 16001); d0 = G(1j*wn); ex = -G(sel+.06j).imag/np.pi
        for ns in (1e-4, 0.):
            D = []
            for k in range(6 if ns else 1):
                z = np.random.default_rng([100+k]); d = d0 + ns*(z.normal(size=N)+1j*z.normal(size=N)); Y = []
                for W in (1., 3., 12.): o = np.linspace(-W, W, 40*int(W)+1); q = _vmatask(lambda: a.continue_pade(wn, d, o, eta_meV=.06))[0]; Y.append(np.interp(sel, o, -q.retarded_function.imag/np.pi))
                D.append(max(float(np.abs(y-Y[0]).sum()/np.abs(ex).sum()) for y in Y))
            ok &= max(D) < .01; out.append(f"{nm}, noise {ns:g}: {max(D):.3f}")
    return bool(ok), "largest change of A between the windows, relative: " + "; ".join(out)

@check("V16-198", "FLEX spectra with method = 'maxent' when the Matsubara window (highest frequency) is not much wider than the self-energy: a self-energy made of two Gaussians must come back within 0.25 of the exact Im Sigma, or with a warning; 64 frequencies at kT = 5 meV, two shapes and a random one; 128 frequencies at 20 meV as control, right and without that warning")
def _():
    import numpy as np, dataclasses, equipoise as eq
    g = _vmatrng(40); v = np.linspace(-6000, 6000, 12001); x = np.linspace(-2500, 2500, 201); out = []; ok = True; ctl = []
    for nm, kT, nf, P in (("Gaussians at -300, 300, wide window", 20., 128, ((2e4, -300., 120.), (2e4, 300., 120.))), ("at -500, 900", 5., 32, ((1e4, -500., 150.), (3e4, 900., 150.))), ("at -1500, 1200", 5., 32, ((3e4, -1500., 150.), (1e4, 1200., 200.))), (f"at -600, {(c := float(g.uniform(900, 1500))):.0f}", 5., 32, ((2e4, -600., 150.), (3e4, c, 150.)))):
        f = _vmatflex(50., kT, 1., 2, nf)[1]; S = lambda z: sum((a*np.exp(-.5*((v-c)/s)**2)/s/(2*math.pi)**.5/(z[:, None]-v)).sum(1) for a, c, s in P); W = np.asarray(f.state.grid.omegas)
        r, why, w = _vmatask(lambda: eq.flex_real_frequency_arpes(dataclasses.replace(f, sigma=np.broadcast_to(S(1j*W).reshape(-1, 1, 1, 1, 1), f.sigma.shape).copy()), omegas_meV=x, eta_broadening_meV=25., method="maxent", k_grid_indices=[(0, 0)])); e = float("nan") if r is None else _vmatL1(r.sigma_retarded_meV[0, :, 0, 0].imag, S(x+25j).imag); new = _vmatown(w, ctl) if nf < 100 else []; ctl += w if nf > 100 else []; ok &= e < .25 or (nf < 100 and (r is None or bool(new))); out.append(f"{nm}, frequencies up to {W.max():.0f} meV: " + ("refused" if r is None else f"{e:.2f}{' (warning)' if new else ''}"))
    return bool(ok), "relative distance " + "; ".join(out)

@check("V16-199", "a solution with converged = False is no solution: spectra made from it must carry a warning about it or be refused; FLEX with two different couplings stopped after 3 and 2 steps, DMFT stopped after 2 steps; converged solutions of both without such a warning as control")
def _():
    import numpy as np, equipoise as eq
    from equipoise import analytic_continuation as a
    out = []; ok = True
    for U, it in ((300., 3), (200., 2), (200., 200), ("DMFT", 2), ("DMFT", 200)):
        if U == "DMFT": f = _vmatask(lambda: eq.run_ed_dmft(U_meV=3., t_meV=1., temperature_K=3., n_bath=3, max_iter=it))[0]; r, why, wl = _vmatask(lambda: a.dmft_real_frequency_spectrum(f))
        else: f = _vmatflex(U, 25., .85, 8, 32, tol=1e-9 if it < 9 else 1e-5, max_iter=it)[1]; r, why, wl = _vmatask(lambda: f.real_frequency_arpes(omegas_meV=np.linspace(-1000, 1000, 101), eta_broadening_meV=30.))
        s = any("converge" in x.lower() and "minimizer" not in x.lower() for x in wl+[why]); ok &= bool(f.converged) == (it > 9) and ((r is None or s) if it < 9 else (r is not None and not s)); out.append(f"{U if U == 'DMFT' else f'FLEX U = {U:g}'}, {it} steps, converged {f.converged}: {'refused' if r is None else 'warning about convergence' if s else 'no word about convergence'}")
    return bool(ok), "; ".join(out)

@check("V16-200", "bosonic data without the zero frequency: chi(0) = sum rule = 1 for the own spectrum cannot be read off; the static weight reported by Pade and MaxEnt must be within 0.2 of it, or there must be a warning (or NaN, or a refusal); kT = 0.6, 0.3 and random; controls, right and without that warning: data with the zero frequency, and data without it but with norm_m0 = 1")
def _():
    import numpy as np
    from equipoise import analytic_continuation as a
    g = _vmatrng(52); x, r, G = _vmatspec1((("g", .35, -1.6, .4), ("g", .25, 0, .2), ("g", .4, 1.9, .6)), 8., 16001); dx = x[1]-x[0]; om = np.linspace(-6, 6, 241); out = []; ok = True; ctl = {"pade": [], "maxent": []}
    for T, n0, k in ((.05, 0, {}), (.1, 1, {"norm_m0": 1.}), (.6, 1, {}), (.3, 1, {}), (float(g.uniform(.25, .7)), 1, {})):
        W = 2*np.pi*T*np.arange(n0, 24); d = np.array([(r*x*x/(x*x+v*v)).sum()*dx if v else 1. for v in W])+0j; con = n0 == 0 or bool(k)
        for m in ctl: q, why, w = _vmatask(lambda: a.continue_matsubara(W, d, om, method=m, statistics="bosonic", **k)); z = float("nan") if q is None else float(q.zero_moment_measured); new = [] if con else _vmatown(w, ctl[m]); ctl[m] += w if con else []; ok &= abs(z-1) < .2 or (not con and (z != z or bool(new))); out.append(f"kT = {T:.2f}{', with zero frequency' if not n0 else ', norm_m0 given' if k else ''}, {m}: " + ("refused" if q is None else f"{z:.3f}{' (warning)' if new else ''}"))
    return bool(ok), "static weight " + "; ".join(out) + " (exact 1)"

@check("V16-201", "quasiparticle weight from the real axis is 1/(1 - dRe Sigma/dw) at w = 0 of the returned self-energy; where this slope is positive there is none (above 1 or negative): NaN or a message about it is right, not another number; Nevanlinna at two couplings; Pade with a negative slope as control, right and without such a message")
def _():
    import numpy as np, equipoise as eq
    from equipoise import analytic_continuation as a
    out = []; ok = True; ctl = []
    for U, nb, m in ((3., 3, "pade"), (2.4, 4, "nevanlinna"), (1.2, 3, "nevanlinna")):
        r = _vmatask(lambda: eq.run_ed_dmft(U_meV=U, t_meV=1., temperature_K=3., n_bath=nb, max_iter=100))[0]; q, why, w = _vmatask(lambda: a.dmft_real_frequency_spectrum(r, method=m)); o = q.omegas_meV; s = float(np.gradient(q.sigma_retarded_meV.real, o)[np.argmin(abs(o))]); z = float(q.quasiparticle_weight_z_real_freq); e = 1/(1-s); t = [str(x) for x in w+list(q.audit["self_energy_audit"].get("warnings") or [])]; new = [x for x in _vmatown(t, ctl) if "quasiparticle" in x.lower() or "slope" in x.lower()]; ctl += t if s < 0 else []
        ok &= (z != z or bool(new)) if s > 0 else abs(z-e) < .1*e; out.append(f"U = {U:g}, {m}: slope {s:+.2f}, 1/(1 - slope) = {e:.3f}, reported {z:.3f}{' (message)' if s > 0 and new else ''} (Matsubara value {r.quasiparticle_weight_z:.3f})")
    return bool(ok), "; ".join(out)

@check("V16-202", "two free or weakly coupled layers at half filling with t_perp larger than the half band width D = 2 t: the bands are separated by 2 (t_perp - D), a band insulator, here at kT below a twenty-fifth of this gap; five fixed cases and a random one; controls that are no band insulator: overlapping bands (t_perp < D), warm and cold, and a chemical potential inside the upper band")
def _():
    import equipoise as eq
    g = _vmatrng(45); t = float(g.uniform(20, 200)); p = float(g.uniform(1.4, 3.))*2*t; Tr = float(g.uniform(.015, .036))*2*(p-2*t)/_VMATK; out = []; ok = True
    for U, t, tp, T, mu, ins in ((0., 120., 600., 80., None, 1), (0., 120., 600., 300., None, 1), (0., 120., 300., 20., None, 1), (0., 1., 6., 1.5, None, 1), (60., 80., 400., 77., None, 1), (0., t, p, Tr, None, 1), (0., 80., 100., 77., None, 0), (0., 100., 160., 40., None, 0), (0., 120., 600., 80., 600., 0)):
        r = eq.run_bilayer_rung_cdmft(U_meV=U, t_meV=t, t_perp_meV=tp, temperature_K=T, mu_meV=mu); l = str(r.regime_diagnosis); i = "insulator" in l and "metal" not in l and "liquid" not in l; ok &= i == bool(ins); out.append(f"U = {U:g}, t = {t:.0f}, t_perp = {tp:.0f} meV, {T:.3g} K ({f'mu = {mu:g} meV, inside the band' if mu else f'gap {max(0, 2*(tp-2*t))/_VMATK/T:.0f} kT'}): {l}")
    return bool(ok), "; ".join(out)

@check("V16-203", "Mott insulator at higher temperature: own exact diagonalisation of the impurity gives -Im Sigma(i w0) > 2 (-Im Sigma(i w1)), a divergence at zero frequency, and double occupancy below 0.01, so that run_ed_dmft must say insulator and the branch of scan_ed_dmft_stm insulating, with both backends; three fixed cases and a random one; metals (U = D, and U = 2 D at kT = D/100) as control. Scans over U = 6, 4.8 t from a metallic start and U = 4, 4.8 t from an insulating start: metal and insulator are both solutions at 4.8 t, so that the branch of each point must be the one of the bath returned with that point (own diagonalisation of it)")
def _():
    import numpy as np, equipoise as eq
    g = _vmatrng(46); t = float(g.uniform(50, 250)); u = float(g.uniform(4.5, 7.)); out = []; ok = True
    for t, U, T, ins in ((200., 1600., 500., 1), (60., 900., 290., 1), (1., 12., 8., 1), (t, 2*u*t, 2*u*t/float(g.uniform(26, 32))/_VMATK, 1), (1., 2., .8, 0), (1., 4., .02/_VMATK, 0)):
        r = eq.run_ed_dmft(U_meV=U, t_meV=t, temperature_K=T, n_bath=3, initial_guess="insulating" if ins else "metallic", max_iter=200); w = np.pi*_VMATK*T*np.array([1, 3.]); q = -_VmatImp(U, 0., r.mu_meV, r.bath_energies_meV, r.bath_hybridizations_meV, _VMATK*T).S(1j*w).imag; L = [str(r.phase_diagnosis)]
        for c in (True, False): L.append(str(eq.scan_ed_dmft_stm("temperature_K", [T], U_meV=U, t_meV=t, n_bath=3, initial_guess="insulating" if ins else "metallic", max_iter=200, use_cpp=c)["points"][0].get("branch")))
        i = [any(k in x.lower() for k in ("insul", "mott")) and "metal" not in x.lower() for x in L]; ok &= all(x == bool(ins) for x in i) and (q[0] > 2*q[1]) == bool(ins); out.append(f"U/D = {U/2/t:.1f}, U/kT = {U/_VMATK/T:.0f}, -Im Sigma {q[0]/t:.3g} t and {q[1]/t:.3g} t, d = {r.double_occupancy:.4f}: " + ", ".join(L))
    for v, st in (([6., 4.8], "metallic"), ([4., 4.8], "insulating")):
        for c in (True, False):
            P = eq.scan_ed_dmft_stm("U_meV", v, t_meV=1., temperature_K=.016/_VMATK, n_bath=3, initial_guess=st, max_iter=400, use_cpp=c)["points"]; L = []; ok &= len(P) == 2
            for U, p in zip(v, P): q = -_VmatImp(U, 0., U/2, p["bath_energies_meV"], p["bath_hybridizations_meV"], .016).S(1j*np.pi*.016*np.array([1, 3.])).imag; own = "insulating" if q[0] > q[1] else "metallic"; ok &= str(p.get("branch")).lower().startswith(own[:5]); L.append(f"{p.get('branch')} ({own})")
            out.append(f"scan U = {v[0]}, {v[1]} t from {st}: " + ", ".join(L))
    return bool(ok), "; ".join(out)

@check("V16-204", "run_bilayer_rung_cdmft with a value that is no number (J_perp or t_prime = nan) has no answer: it must be refused, or give NaN and converged = False; the same call with J_perp = 0.4 meV as control")
def _():
    import equipoise as eq
    out = []; ok = True; n = float("nan")
    for k in ({"J_perp_meV": n}, {"t_prime_meV": n}, {"J_perp_meV": n, "U_meV": 2.}, {"J_perp_meV": .4}):
        r, why, w = _vmatask(lambda: eq.run_bilayer_rung_cdmft(**{**dict(U_meV=4., t_perp_meV=.6, n_bath=2, max_iter=200), **k})); bad = any(v != v for v in k.values()); d = None if r is None else float(r.double_occupancy); ok &= (r is None or (d != d and not r.converged)) if bad else (r is not None and bool(r.converged) and 0 < d < .25); out.append(f"{k}: " + ("refused" if r is None else f"converged {r.converged}, d = {d:.4f}, {r.regime_diagnosis}"))
    return bool(ok), "; ".join(out)

@check("V16-205", "bilayer with in-plane hopping t but n_bath = 0: there is nothing that can stand for the hopping, the result is the one of the isolated dimer; the hybridisation left out is t^2 G, of the order of t itself (the same for a hopping t_prime on the square lattice), so 'converged' with residual 0 is false; refusal, warning, converged = False or a residual above 0.01 t is right; t = t_prime = 0 as control, where the dimer is exact")
def _():
    import equipoise as eq
    out = []; ok = True
    for U, t, tp, t2 in ((6., 1., .6, 0.), (2., 1.5, .4, 0.), (0., 80., 30., 0.), (6., 0., .6, .5), (6., 0., .6, 0.)):
        r, why, w = _vmatask(lambda: eq.run_bilayer_rung_cdmft(U_meV=U, t_meV=t, t_perp_meV=tp, temperature_K=3. if t < 9 else 290., n_bath=0, **(dict(lattice="square_2d", t_prime_meV=t2) if t2 else {}))); d = None if r is None else float(r.self_consistency_delta_diff_meV)
        s = r is None or bool(w) or not r.converged or d > .01*(t or t2); ok &= s if t or t2 else (r is not None and bool(r.converged)); out.append(f"U = {U:g}, t = {t:g}, {f't_prime = {t2:g}, ' if t2 else ''}t_perp = {tp:g} meV: " + ("refused" if r is None else f"converged {r.converged}, residual {d:g} meV{' (warning)' if w else ''}"))
    return bool(ok), "; ".join(out)

@check("V16-206", "impurity with bath, field along z on the impurity level, own exact diagonalisation: chi_xx and chi_zz per orbital (4 x 0.0323278 emu meV/mol x Kubo susceptibility of the total spin) and ln Z, equal for both backends (absolute or counted from the ground state); two parameter sets and a random one; chi in zero field as control (ln Z must agree there too)")
def _():
    import numpy as np, equipoise as eq
    from equipoise import dmft
    g = _vmatrng(49); out = []; ok = True
    for h, U, ef, eb, vb, T in ((.9, 3., -1.1, [-.9, .2], [.5, .25], 8.), (.6, 2., -.6, [-.5, .7], [.4, .3], 5.), (float(g.uniform(.8, 1.5)), 4., -1.4, [-.6, .5], [.3, .45], 6.), (0., 3., -1.1, [-.9, .2], [.5, .25], 8.)):
        I = _VmatImp(U, ef, 0., eb, vb, _VMATK*T, h); ex = [4*.0323278*I.chi(o)/3 for o in (I.sx, I.sz)]; R = []; Z = []
        for c in (True, False): t = dmft.solve_finite_t_anderson_impurity(temperatures_K=[T], U_f_meV=U, eps_f_meV=ef, bath_energies_meV=eb, bath_hybridizations_meV=vb, hz_imp_meV=h, use_cpp=c).sector_greens.thermodynamics; x = np.asarray(t.chi_kubo_tensor_emu_per_mol).reshape(-1, 3, 3)[0]; R.append((float(x[0, 0]), float(x[2, 2]))); Z.append(float(np.ravel(t.log_partition_function)[0]))
        ok &= all(abs(a-b) < .01*b for r in R for a, b in zip(r, ex)) and (abs(Z[0]-Z[1]) < 1e-4*abs(I.lnZ) and min(abs(Z[0]-I.lnZ), abs(Z[0]-I.lnZ0)) < 1e-4*abs(I.lnZ)); out.append(f"h = {h:.2f} meV: chi_xx {R[0][0]:.5f} and {R[1][0]:.5f} (exact {ex[0]:.5f}), chi_zz {R[0][1]:.5f} and {R[1][1]:.5f} (exact {ex[1]:.5f}), ln Z {Z[0]:.3f} and {Z[1]:.3f} (exact {I.lnZ:.3f})")
    return bool(ok), "; ".join(out)

@check("V16-207", "metal and insulator coexist (Bethe lattice, D = 2 t, kT = 0.008 D): run_ed_dmft from the two starts gives two solutions, which an own exact diagonalisation confirms (hybridisation = t^2 G within 12 %, the accuracy of three bath levels, weights Z that differ by more than a factor 5), so that audit_ed_dmft_bath_sensitivity with default options must not say 'no hysteresis': True, None or a message about unconverged runs; two couplings; U = 1.5 D as control, where 'no hysteresis' is the right answer")
def _():
    import numpy as np, equipoise as eq
    from equipoise import dmft
    out = []; ok = True; T = .016/_VMATK; w = np.pi*.016*(2*np.arange(12)+1)
    for U, t, co in ((4.8, 1., 1), (490., 100., 1), (3., 1., 0)):
        Z = []; D = []
        for ig in ("metallic", "insulating"): r = _vmatask(lambda: eq.run_ed_dmft(U_meV=U, t_meV=t, temperature_K=T*t, n_bath=3, initial_guess=ig, max_iter=400))[0]; g = _VmatImp(U, 0., r.mu_meV, r.bath_energies_meV, r.bath_hybridizations_meV, .016*t).G(1j*w*t); d = (np.asarray(r.bath_hybridizations_meV)**2/(1j*w[:, None]*t-r.bath_energies_meV)).sum(1); Z.append(r.quasiparticle_weight_z); D.append(float(abs(t*t*g-d).max()/abs(d).max()))
        two = max(Z) > 5*min(Z) and max(D) < .12; a, why, wl = _vmatask(lambda: dmft.audit_ed_dmft_bath_sensitivity(U_meV=U, t_meV=t, temperature_K=T*t)); h = a.coexistence_hysteresis_detected; s = any("converge" in x.lower() for x in wl+[str(y) for y in (getattr(a, "warnings", None) or [])]); n = sum(not x["converged"] for x in a.runs)
        ok &= (two and (h is None or bool(h) or s)) if co else (not two and h is not None and not h and not s); out.append(f"U/D = {U/2/t:g}: Z = {Z[0]:.4f} and {Z[1]:.4f} (own residual {D[0]:.3f}, {D[1]:.3f}); audit: hysteresis {h}, {n} of {len(a.runs)} runs not converged{' (message)' if s else ''}")
    return bool(ok), "; ".join(out)

@check("V16-208", "the misfit between the bath and the hybridisation it must represent belongs to the converged solution: the same solution reached with mixing 1, 0.5 and 0.2 must report the same bath_fit_cost, for the bonding and for the antibonding bath; two bilayers at half filling and a doped one, where the two baths differ; with mixing 1 the target is the hybridisation itself, so this value is the right one; the single-site solver as control")
def _():
    import equipoise as eq
    out = []; ok = True
    for nm, f in (("bilayer U = 4", lambda m: eq.run_bilayer_rung_cdmft(U_meV=4., t_meV=1., t_perp_meV=.6, temperature_K=3., n_bath=2, mixing=m, max_iter=400)), ("bilayer U = 2", lambda m: eq.run_bilayer_rung_cdmft(U_meV=2., t_meV=1., t_perp_meV=.3, temperature_K=4., n_bath=2, mixing=m, max_iter=400)), ("bilayer U = 4, mu = 0.8 meV", lambda m: eq.run_bilayer_rung_cdmft(U_meV=4., t_meV=1., t_perp_meV=.6, mu_meV=.8, temperature_K=3., n_bath=2, mixing=m, max_iter=400)), ("single site U = 4", lambda m: eq.run_ed_dmft(U_meV=4., t_meV=1., temperature_K=3., n_bath=2, mixing=m, max_iter=400))):
        R = [_vmatask(lambda: f(m))[0] for m in (1., .5, .2)]; C = [[float(getattr(r, k)) for r in R] for k in ("bath_fit_cost", "bath_fit_cost_bonding", "bath_fit_cost_antibonding") if hasattr(R[0], k)]; d = [float(r.double_occupancy) for r in R]; ok &= all(r.converged for r in R) and max(d)-min(d) < 1e-3 and len(C) > 0 and all(c[0] > 0 and all(abs(x/c[0]-1) < .15 for x in c) for c in C); out.append(f"{nm}: cost " + " and ".join(", ".join(f"{x:.3g}" for x in c) for c in C) + f" (double occupancy {d[0]:.4f}, {d[1]:.4f}, {d[2]:.4f})")
    return bool(ok), "; ".join(out)

@check("V16-209", "own diagonalisation of an antiferromagnetic 8-ring (J = 0.421 meV, saturation at 7.27 T): S at 6 T and dM/dT at 8 T of scan_sse_thermodynamic_map, both at 0.8 K, belong to these points; neighbouring fields of the user's grid must not enter; 5 fixed fields and 6 fields with random distances; the magnetisation of the same maps as control. The limits (12 % for S, 25 % for dM/dT) are 4 times the scatter of the direct values or more")
def _():
    import numpy as np, equipoise as eq
    g = _vmatrng(55); J, n, T0 = .421, 8, .8; b = [(i, (i+1) % n, J, J) for i in range(n)]; out = []; ok = True; d = float(g.uniform(1.6, 2.8))
    def ex(B): c = _VmatSpin(n, b, 2*_VMATB*B); M = lambda t: 2*float(c.w(t)@np.real(np.diag(c.op([1]*n, "z"))))/n; return c.ent(T0), (M(T0*1.01)-M(T0*.99))/(.02*T0), M(T0)
    (S, _, m6), (_, D, m8) = ex(6.), ex(8.)
    for F in ([3., 6., 8., 11., 14.], [6-2*d, 6-d, 6., 8., 8+d, 8+2*d]):
        r, why, w = _vmatask(lambda: eq.scan_sse_thermodynamic_map(_vmatspec(n, b), [.6, T0, 1.05, 1.35], F, field_direction=(0, 0, 1), n_therm=500, n_sweeps=6000)); v = lambda k, B: float(getattr(r, k)[1, F.index(B)]); s6, d8, a, c = v("entropy_J_per_mol_K", 6.), v("dMdT_muB_per_K", 8.), v("magnetization_muB_per_ion", 6.), v("magnetization_muB_per_ion", 8.)
        ok &= abs(s6-S) < .12*S and abs(d8-D) < .25*abs(D) and abs(a-m6) < .03 and abs(c-m8) < .03; out.append(f"fields {', '.join(f'{x:.2f}' for x in F)} T: S(6 T) {s6:.3f} (exact {S:.3f}) J/mol K, dM/dT(8 T) {d8:+.4f} (exact {D:+.4f}), M {a:.3f}, {c:.3f} (exact {m6:.3f}, {m8:.3f})")
    return bool(ok), "; ".join(out)

@check("V16-210", "a Van Vleck term chi_VV adds chi_VV H to the moment (0.02 emu/mol = 0.0358 mu_B/T): M(H) of run_sse_thermodynamics against own diagonalisation of a dimer, a 6-ring, a single spin and a 4-ring with random values and the field along x, plus this term, because the susceptibility contains it as well, or a warning that the control does not carry; chi_VV = 0 as control")
def _():
    import numpy as np, equipoise as eq
    g = _vmatrng(56); out = []; ok = True; ctl = []
    for n, J, B, x in ((6, .421, 6., 0.), (2, .6, 3., .02), (6, .421, 6., .02), (6, .8, 9., .01), (1, 0., 5., .02), (4, *(float(g.uniform(*q)) for q in ((.3, .8), (3., 8.), (.01, .02))))):
        b = [(i, (i+1) % n, J, J) for i in range(n if n > 2 else n-1)]; c = _VmatSpin(n, b, 2*_VMATB*B); m0 = 2*float(c.w(4.)@np.real(np.diag(c.op([1]*n, "z"))))/n; e = m0 + x/5584.94*1e4*B
        r, why, w = _vmatask(lambda: eq.run_sse_thermodynamics(_vmatspec(n, b, metadata={"operator_dictionary": {"chi_vv_emu_per_mol": (x*np.eye(3)).tolist()}}), [4.], field_tesla=(B, 0, 0) if n == 4 else (0, 0, B), n_therm=400, n_sweeps=20000, seed=5)); m = float(r.magnetization_per_site_muB[0]); new = _vmatown(w, ctl) if x else []; ctl += w; ok &= abs(m-e) < .03 or bool(new); out.append(f"{n} site{'s'[:n > 1]}, {B:.3g} T, chi_VV = {x:.3g}: M = {m:.4f} (exact {e:.4f}){' (warning)' if new else ''}")
    return bool(ok), "; ".join(out) + " mu_B per site"

@check("V16-211", "only J/kT matters: S(q,w) of an 8-ring with the default frequency window, in units of J, is the same curve for J = 0.02 meV as for J = 1 meV; J = 0.02, 0.005 and random, or a warning that J = 1 meV does not give; J = 1 meV as control, its mean energy within 15 % of own diagonalisation")
def _():
    import numpy as np, equipoise as eq
    g = _vmatrng(57); n = 8; out = []; ok = True; x = np.linspace(.05, 3., 60); c = _VmatSpin(n, [(i, (i+1) % n, 1., 1.) for i in range(n)]); T1 = .5/_VMATK; O = np.abs(c.op([(-1)**i for i in range(n)], "z"))**2; D = c.E[:, None]-c.E[None]; mean = float((O*c.w(T1)[None]*D*(D > 1e-9)).sum()/(O*c.w(T1)[None]*(D > 1e-9)).sum()); ref = None; ctl = []
    for J in (1., .02, .005, float(g.uniform(.01, .05))):
        b = [(i, (i+1) % n, J, J) for i in range(n)]; r = eq.run_sse_thermodynamics(_vmatspec(n, b, site_positions=[[float(i), 0, 0] for i in range(n)]), [T1*J], q_vectors=[[math.pi, 0, 0]], n_matsubara=8, n_therm=500, n_sweeps=8000, seed=8); k, why, w = _vmatask(lambda: eq.continue_sse_dynamical_structure_factor(r)); o = np.asarray(k.omegas_meV)/J; y = np.interp(x, o, np.asarray(k.sqw_zz_per_meV)[0]*J); new = _vmatown(w, ctl) if J < 1 else []; ctl += w if J == 1 else []; ref = y if ref is None else ref; d = _vmatL1(y, ref); st = float(np.diff(o).max()); av = float((y*x).sum()/y.sum()); ok &= d < .3 and abs(av/mean-1) < .15 if J == 1 else d < .3 or bool(new); out.append(f"J = {J:.3g} meV: grid step {st:.2g} J, distance {d:.2f}, mean energy {av:.2f} J{' (warning)' if new else ''}")
    return bool(ok), "; ".join(out) + f" (own mean excitation energy {mean:.2f} J)"

@check("V16-212", "almost Ising antiferromagnet on the square lattice, Jxy <= 0.1 Jz, weak coupling J' between the layers. For Jxy = 0 the ordering temperature lies between the exact value of one layer, 0.567 Jz (Onsager, S = 1/2), and the one at which 2 J' chi = 1 with the exact chi of one layer: 0.606, 0.641, 0.722 Jz for J' = 0.01, 0.03, 0.1 Jz (own Monte Carlo for J' = 0.1 Jz: 0.69). Limits 0.45 Jz (small clusters give less) and 5 % above; NaN, a refusal or a warning is right as well, 0 K without a warning is wrong. Controls that must give a value and no such warning: Heisenberg magnet, 0.3-0.7 J (Yasuda et al. 2005: 0.49 J), and the same magnet above the saturation field 4 J, no order")
def _():
    import numpy as np, equipoise as eq
    g = _vmatrng(32); out = []; ok = True; ctl = []; X = (.3, .4, .5, .6, .7, .9)
    for z, x, jp, h, lo, hi in ((1., 1., .1, 0., .3, .7), (1., 1., .1, 6., -1e-9, 1e-9), (1., .1, .01, 0., .45, .636), (3., .1, .1, 0., .45, .758), (1., float(g.uniform(.02, .1)), .03, 0., .45, .673)):
        J = np.diag([x*z, x*z, z]); r = [eq.run_sse_thermodynamics(eq.CrystalSpinGraph.from_unit_cell([[1., 0], [0, 1.]], [[0., 0]], [(0, 0, (1, 0), {"J_tensor": J}), (0, 0, (0, 1), {"J_tensor": J})], shape=(L, L)).to_spec(), np.array(X)*z/_VMATK, field_tesla=(0, 0, h*z/2/_VMATB), n_therm=200, n_sweeps=1000, seed=L) for L in (4, 8)]
        q, why, w = _vmatask(lambda: eq.estimate_quasi2d_neel_temperature(r[1], jp*z, sse_2d_small=r[0])); t = q.neel_temperature_K*_VMATK/z if q else float("nan"); new = _vmatown(w, ctl); ctl += w if x == 1 else []
        ok &= lo <= t <= hi or (x < 1 and (t != t or bool(new))); out.append(f"Jz = {z:g} meV, Jxy = {x:.2f} Jz, J' = {jp:g} Jz{f', field {h:g} J' if h else ''}: " + (f"T_N = {t:.3f} Jz, {q.regime}" if q else "refused") + (" (warning)" if new and x < 1 else ""))
    return bool(ok), "; ".join(out)

@check("V16-213", "own diagonalisation of a 6-ring: energy per site for very small Jxy with the field at the spin flip, and for couplings of a few 1e-6 meV; no crash, within 4 standard errors + 1 %; random small Jxy; Jxy = 0.3 as control")
def _():
    import numpy as np, equipoise as eq
    g = _vmatrng(33); out = []; ok = True
    for x, z, h, T in ((1e-4, .7, .7, 3.), (3e-4, 1.1, 1.1, 3.), (3e-6, 3e-6, 0., 2e-5), (float(10**g.uniform(-5, -3.7)), .9, .9, 4.), (.3, .7, .7, 3.)):
        b = [(i, (i+1) % 6, x, z) for i in range(6)]; e = _VmatSpin(6, b, h).u(T)
        try: r = eq.run_sse_thermodynamics(_vmatspec(6, b), [T], field_tesla=(0, 0, h/2/_VMATB), n_therm=300 if z > .1 else 50, n_sweeps=3000 if z > .1 else 200, seed=3); v = float(r.internal_energy_per_site_meV[0]); s = float(r.internal_energy_err_meV[0]); good = abs(v-e) < 4*s+.01*abs(e)+.003*max(x, z); t = f"{v:.4g}({s:.1g})"
        except Exception as q: good, t = False, f"{type(q).__name__} ({str(q)[:50]})"
        ok &= good; out.append(f"Jxy = {x:.2g}, Jz = {z:.2g}, field {h:g} meV: {t} (exact {e:.4g})")
    return bool(ok), "; ".join(out) + " meV"

@check("V16-214", "classical dimers in a field, own two-angle quadrature: field_tesla of run_classical_spin_mc is the field, also when the lattice object was built with another one; J = 0.8 meV and a random coupling at 6 K; lattice built without a field as control; a pinning field of 2 meV on every third free spin must stay when the uniform field changes (Langevin function)")
def _():
    import numpy as np, equipoise as eq
    from equipoise.classical_mc import ClassicalSpinLattice as CL, run_classical_spin_mc as run
    g = _vmatrng(34); T, S = 6., .5; out = []; ok = True
    def exact(J, B):
        x, w = np.polynomial.legendre.leggauss(80); b = 1/_VMATK/T; h = 2*_VMATB*B; p, q = np.meshgrid(x, x, indexing="ij"); W = np.outer(w, w)*np.exp(-b*J*S*S*p*q + b*h*S*(p+q))*np.i0(b*J*S*S*np.sqrt((1-p*p)*(1-q*q))); return float((W*(p+q)/2).sum()/W.sum())
    f = lambda L, B: float(run(L, [T], field_tesla=(0, 0, B), n_therm=200, n_sweeps=3000, seed=11).magnetization_m_over_msat[0]); lang = lambda h: 1/math.tanh(h*S/_VMATK/T) - _VMATK*T/h/S
    for J, B0, B in ((.8, 12., 0.), (.8, 12., 4.), (.8, 12., 12.), (float(g.uniform(-1., 1.)), 8., 16.), (.8, 0., 12.)):
        m = f(CL.from_spec(eq.SpinModelSpec(family="custom_spin_lattice", num_spins=64, custom_bonds=[(2*i, 2*i+1, J*np.eye(3)) for i in range(32)]), field_tesla=(0, 0, B0)), B); e = exact(J, B)
        ok &= abs(m-e) < .02; out.append(f"J = {J:.2f} meV, lattice built at {B0:g} T, run at {B:g} T: {m:.3f} (exact {e:.3f})")
    for B0 in (0., 12.):
        m = f(CL.from_spec(eq.SpinModelSpec(family="triangular_2d", l1=6, l2=6, boundary="torus", J=1e-6, g_ab=2., g_c=2., pinning_field=2., pinning_sublattice=1), field_tesla=(0, 0, B0)), 3.); h = 6*_VMATB; e = (2*lang(h)+lang(h+2))/3; ok &= abs(m-e) < .02; out.append(f"pinned spins, built at {B0:g} T, run at 3 T: {m:.3f} (exact {e:.3f})")
    return bool(ok), "M/M_sat " + "; ".join(out)

@check("V16-215", "ferromagnet: spin-wave energy h + 2 S J sum (1 - cos k d) at every momentum of the default path of run_lswt_experiment, or a warning that the finite cluster does not hold these momenta; triangular 3x3, own square lattice 4x4 with random J; controls without such a warning: the square lattice at its own momenta 2 pi (i, j)/4 and a ring of the chain family")
def _():
    import numpy as np, equipoise as eq
    from equipoise.lswt import run_lswt_experiment as run
    g = _vmatrng(35); h, S, s3 = .2, .5, 3**.5; Jr = float(g.uniform(.5, 2.)); out = []; ok = True; ctl = []; tri = lambda J: eq.SpinModelSpec(family="triangular_2d", boundary="torus", B_cubic=(0, 0, h), l1=3, l2=3, J=-J, Jz=-J); D3 = ((1, 0, 0), (.5, s3/2, 0), (-.5, s3/2, 0)); D2 = ((1, 0, 0), (0, 1, 0))
    sq = lambda J: eq.CrystalSpinGraph.from_unit_cell([[1., 0], [0, 1.]], [[0., 0]], [(0, 0, d, {"J_tensor": -J*np.eye(3)}) for d in ((1, 0), (0, 1))], shape=(4, 4), B_field=(0, 0, h)).to_spec(); own = [[math.pi*i/2, math.pi*j/2, 0.] for i in range(4) for j in range(3)]
    for nm, sp, J, D, k in (("square 4x4 at its own momenta", sq(1.3), 1.3, D2, {"q_points": own}), ("ring of 6", eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, num_spins=6, boundary="ring", bc_x="periodic", Jx=-1.3, Jy=-1.3, Jz=-1.3, J=-1.3, hz=h), 1.3, ((1, 0, 0),), {}), ("triangular 3x3", tri(1.3), 1.3, D3, {}), ("square 4x4", sq(Jr), Jr, D2, {})):
        r, why, w = _vmatask(lambda: run(sp, n_q_path=16, **k)); s = r["lswt_spectrum"]; w = w + [str(x) for x in s.get("warnings") or []]; con = nm[0] == "r" or bool(k); new = _vmatown(w, ctl); ctl += w if con else []; q = np.asarray(s["q_points"], float); I = np.abs(np.asarray(s["ins_unpolarized_mode_weights_muB2"])); m = (np.asarray(s["omegas_meV"])*I).sum(1)/I.sum(1); e = np.array([h + 2*S*J*sum(1-math.cos(float(np.dot(k, d))) for d in D) for k in q]); d = float(np.abs(m-e).max()); W = float(e.max()-h)
        ok &= d < .02*W or (not con and bool(new)); out.append(f"{nm}: off by up to {d:.3f} of {W:.2f} meV{' (warning)' if new and not con else ''}")
    return bool(ok), "; ".join(out)

@check("V16-216", "which interactions the training data cannot fix: the set of orbits that take part in the null space of the design matrix (own singular value decomposition) must equal unidentified_orbit_indices; ternary cells, fewer data than orbits, three data sets, one random; enough data as control (empty list)")
def _():
    import numpy as np, equipoise as eq
    El = ("Cu", "Au", "Ag"); out = []; ok = True; c = eq.build_cluster_space(_vmatst([[3., 0, 0], [0, 3., 0], [0, 0, 12.]], [("X", "Cu", (0, 0, 0))]), {"X": El}, pair_cutoff_angstrom=6.1); N = len(c.orbits)
    for nt, g in ((N-1, np.random.default_rng(3)), (N-3, np.random.default_rng(4)), (N-2, _vmatrng(58)), (3*N, np.random.default_rng(5))):
        T = []
        for _ in range(nt): n, m = [(3, 3), (4, 3), (4, 4), (5, 3)][g.integers(4)]; o = g.choice(3, (n, m), p=g.dirichlet([2, 2, 2])); T.append((_vmatst([[3.*n, 0, 0], [0, 3.*m, 0], [0, 0, 12.]], [("X", El[o[i, j]], (i/n, j/m, 0)) for i in range(n) for j in range(m)]), float(g.normal())))
        f = _vmatask(lambda: eq.fit_cluster_expansion(c, T, alpha=1e-10, subtract_composition_reference=False))[0]; A = np.array([eq.compute_correlation_vector(c, s) for s, e in T]); u, s, v = np.linalg.svd(A, full_matrices=True); k = int((s > 1e-9*s[0]).sum()); z = v[k:]; tr = {i for i in range(A.shape[1]) if len(z) and np.abs(z[:, i]).max() > 1e-6}; q = set(int(i) for i in f.certificate.unidentified_orbit_indices); ok &= q == tr; out.append(f"{nt} structures, {A.shape[1]} orbits: {len(q)} listed, {len(tr)} not fixed by the data")
    return bool(ok), "; ".join(out)

@check("V16-217", "defects with formation energy E_f: fraction 1/(1 + exp(E_f/kT)), whichever species of the pair is written first in allowed_species; oxygen vacancies at 1000 K with a fixed and a random energy, model built with host_species = 'O', and Ce on a Gd site; a refusal or a warning that the controls do not give is right as well; controls that must give the number: host written first, and host_species given to the function too")
def _():
    import equipoise as eq
    g = _vmatrng(59); out = []; ok = True; ctl = []
    for al, H, E, k in ((("O", "Va"), "O", .6, {}), (("Va", "O"), "O", .6, {"host_species": "O"}), (("Va", "O"), "O", .6, {}), (("Va", "O"), "O", float(g.uniform(.3, 1.)), {}), (("Ce", "Gd"), "Gd", .45, {})):
        cs = eq.build_cluster_space(_vmatst([[3.9, 0, 0], [0, 3.9, 0], [0, 0, 5.]], [("X", H, (0, 0, 0))]), {"X": al}, pair_cutoff_angstrom=0.); r, why, w = _vmatask(lambda: eq.evaluate_dilute_defect_equilibrium(eq.build_defect_lattice_gas_ce(cs, {"X": E}, host_species=H), (1000.,), **k)); e = 1/(1+math.exp(E/(KB*1000))); q = None if r is None else float(r.total_defects_per_prim[0]); con = al[0] == H or bool(k); new = [] if con else _vmatown(w, ctl); ctl += w if con else []
        ok &= (q is not None and abs(q/e-1) < .01) or (not con and (q is None or bool(new))); out.append(f"{al}, host {H}{' given twice' if k else ''}, E_f = {E:.2f} eV: " + ("refused" if q is None else f"{q:.3e}{' (warning)' if new else ''}") + f" (exact {e:.3e})")
    return bool(ok), "defect fraction " + "; ".join(out)

@check("V16-218", "canonical Monte Carlo without a composition: the result is a composition drawn from the seed, so the same call with two seeds describes two different alloys; it must be refused, warned about, or not depend on the seed; two cell sizes; controls, right and without such a warning: 16 Cu of 64 atoms given in two ways, and the semi-grand-canonical ensemble without a composition (free alloy, equal chemical potentials: half Cu)")
def _():
    import equipoise as eq
    out = []; ok = True; ctl = []; cs = eq.build_cluster_space(_vmatst([[3.9, 0, 0], [0, 3.9, 0], [0, 0, 3.9]], [("X", "Cu", (0, 0, 0))]), {"X": ("Cu", "Au")}, pair_cutoff_angstrom=4.); m = eq.ClusterExpansionModel.from_orbit_eci(cs, [0.]*len(cs.orbits)); c = {"Cu": 16, "Au": 48}
    for dims, nm, k, e in (((4, 4, 4), "species_counts", {"species_counts": c}, .25), ((4, 4, 4), "sublattice_species_counts", {"sublattice_species_counts": {"X": c}}, .25), ((4, 4, 4), "semi-grand-canonical", {"ensemble": "semi_grand_canonical", "chemical_potentials_eV": {"Cu": 0., "Au": 0.}}, .5), ((4, 4, 1), "no composition", {}, None), ((4, 4, 4), "no composition", {}, None)):
        R = [_vmatask(lambda: eq.run_configurational_mc(m, supercell_dims=dims, temperatures_K=[900.], n_equilibration_sweeps=20, n_production_sweeps=50 if e != .5 else 400, seed=s, **k)) for s in range(5)]; x = [None if r is None else round(list(r.points[0].sublattice_occupancies.values())[0]["Cu"], 3) for r, why, w in R]
        if e: ok &= None not in x and all(abs(v-e) < (.04 if e == .5 else 1e-6) for v in x); ctl += [y for r, why, w in R for y in w]; new = False
        else: new = all(r is None or bool(_vmatown(w, ctl)) for r, why, w in R); ok &= new or (None not in x and max(x)-min(x) < 1e-9)
        out.append(f"{dims}, {nm}: Cu fraction for seeds 0-4 " + ", ".join("refused" if v is None else f"{v}" for v in x) + (" (warning)" if new and None not in x else ""))
    return bool(ok), "; ".join(out)

@check("V16-219", "projwfc.x files as Quantum ESPRESSO writes them: atom labels with a hyphen (V-h, W-2; pw.x allows X, X*, X_* and X-* with up to 3 characters) in the file names and in the list of states of the printed output, and numbers with a three-digit exponent (0.100-103 = 1e-104); DOS at E_F and occupied weight from the Gaussian that was written; plain label Fe1 as control")
def _():
    import tempfile, numpy as np
    from equipoise import abinitio as ab
    E = np.arange(-2., 12., .01); y = 10*np.exp(-.5*((E-5.8)/.8)**2)/.8/(2*np.pi)**.5; ef = 6.3; D = 10*math.exp(-.5*(.5/.8)**2)/.8/(2*math.pi)**.5; O = 5*(1+math.erf(.5/.8/2**.5)); out = []; ok = True; F = lambda v, big: "0.100-103" if big and v < 1e-3 else f"{v:.3E}"
    for lab, el, big in (("V-h", "V", False), ("W-2", "W", False), ("Fe", "Fe", True), ("Fe1", "Fe", False)):
        with tempfile.TemporaryDirectory() as d:
            for name in ("x.pdos_tot", f"x.pdos_atm#1({lab})_wfc#1(d)"): open(os.path.join(d, name), "w").write("# E (eV)  ldos(E)  pdos(E)\n" + "".join(f"{e:8.3f} {F(v, big)} {F(v, big)}\n" for e, v in zip(E, y)))
            r, why, w = _vmatask(lambda: ab.parse_qe_projwfc_output("     Atomic states used for projection\n     (read from pseudopotential files):\n\n" + "".join(f"     state #{m:4d}: atom   1 ({lab:<3s}), wfc  1 (l=2 m={m:2d})\n" for m in range(1, 6)) + "\n     JOB DONE.\n", pdos_dir=d, fermi_energy_eV=ef))
        q = [v for k, v in (r["pdos_by_element_shell"] if r else {}).items() if k == el + "_d"]; a, b = (q[0]["ldos_at_ef"], q[0]["occupied_weight"]) if q else (float("nan"),)*2; n = len([x for x in (r or {}).get("atomic_states") or [] if x["element"] == el and x["l"] == 2]); ok &= abs(a-D) < .01*D and abs(b-O) < .02*O and n == 5; out.append(f"{lab}{', three-digit exponents' if big else ''}: " + (why[:60] if r is None else (f"DOS {a:.3f}, occupied {b:.3f}" if q else "no d channel") + f", {n} of 5 states listed"))
    return bool(ok), "; ".join(out) + f" (exact {D:.3f}, {O:.3f})"

@check("V16-220", "with_perturbation of a tight-binding model: a scale for a pair of sites that does not exist (for example counted from 1) changes nothing and must be refused or warned about, as for site shifts; two such pairs and a scale with both sites wrong; controls that must work without such a warning: two existing pairs, one of them the same site in two cells, halved")
def _():
    import numpy as np, equipoise as eq
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]]); h = np.zeros((3, 2, 2), complex); h[0] = [[0, -300.], [-300., 50.]]; h[1, 0, 1] = h[2, 1, 0] = -120.; h[1, 0, 0] = h[2, 0, 0] = -40.; t = eq.WannierTightBinding(num_wann=2, r_vectors=R, ndegen=np.ones(3, int), h_r_meV=h, orbital_site_indices=[0, 1], orbital_labels=["a", "b"]); out = []; ok = True; ctl = []
    for p, e in (((0, 1), (-150., -40.)), ((0, 0), (-300., -20.)), ((1, 2), None), ((0, 7), None), ((5, 6), None)):
        r, why, w = _vmatask(lambda: t.with_perturbation(site_pair_hopping_scales={p: .5})); v = None if r is None else (float(np.asarray(r.h_r_meV)[0][0, 1].real), float(np.asarray(r.h_r_meV)[1][0, 0].real)); new = [] if e else _vmatown(w, ctl); ctl += w if e else []; ok &= (r is None or bool(new)) if e is None else (v is not None and max(abs(a-b) for a, b in zip(v, e)) < 1e-6); out.append(f"pair {p}: " + ("refused" if r is None else f"hoppings {v[0]:.0f} and {v[1]:.0f} meV{' (warning)' if new else ''}"))
    return bool(ok), "; ".join(out) + " (sites are 0 and 1, hoppings -300 meV between them and -40 meV from site 0 to site 0 of the next cell)"

# ==================== V16-221 to V16-255: stray-field relaxometry, NMR/NQR/ODMR, open systems, ruby pairs, excitation migration

_vopen_MU0, _vopen_MUB, _vopen_HB, _vopen_MEV = 4e-7*math.pi, 9.2740100783e-24, 1.054571817e-34, 1.602176634e-22   # SI

_vopen_GE = 2.0028*_vopen_MUB/6.62607015e-34*1e-6   # MHz per T of the sensor spin

def _vopen_rng(k): return np.random.default_rng([int(os.environ.get("AUDIT_SEED", "16")), k])

def _vopen_try(f, known=None):
    """(result or None, text of the refusal, warnings). known: a set shared by the runs of one check; the first run (the control) only fills it, later runs report the warnings that the control did not give"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: r, why = f(), ""
        except (ValueError, NotImplementedError, KeyError) as e:
            if isinstance(e, KeyError) and len(str(e)) < 25: raise   # a bare key is a crash, not a refusal
            r, why = None, f"refused ({str(e)[:60]})"
    w = [str(x.message) for x in w]+[str(x) for x in ((r.get("warnings") if isinstance(r, dict) else None) or [])]
    if known is not None:
        key = lambda t: "".join(c for c in t if c.isalpha()); first = not known; known.update(["control done"]*first+[key(t) for t in w]*first); w = [t for t in w if key(t) not in known]
    return r, why, w

def _vopen_ops(s):
    m = np.arange(s, -s-.1, -1); p = np.diag(np.sqrt(s*(s+1)-m[1:]*(m[1:]+1)), 1); return (p+p.T)/2+0j, (p-p.T)/2j, np.diag(m)+0j

def _vopen_expm(M, t):
    A = np.asarray(M)*t; k = max(0, int(math.ceil(math.log2(np.abs(A).sum(0).max()+1e-300)))+5); A = A/2.**k; X = T = np.eye(len(A))+0*A
    for j in range(1, 14): T = T@A/j; X = X+T
    for _ in range(k): X = X@X
    return X

def _vopen_sheet(d, axis, area, s0=1.):
    """1/T1 (single transition) in 1/s at height d above a sheet of uncorrelated moments: S = s0 muB^2/meV per component and site, area per site in A^2.
    Integral of the squared dipole field over the sheet: 3 gamma^2 mu0^2 (3 - nz^2) S/(128 pi d^4 area)."""
    n = np.array(axis, float); n /= np.linalg.norm(n); g = 2.0028*_vopen_MUB/_vopen_HB
    return 3*g**2*_vopen_MU0**2*(3-n[2]**2)/(128*math.pi*(d*1e-10)**4)*s0*_vopen_MUB**2*_vopen_HB/_vopen_MEV/(area*1e-20)

def _vopen_free(family, q=None, **kw):
    """S(q, w) of a cluster whose spins are free (coupling 1e-9 meV at 15 K), so S does not depend on q: (result object, S per component at 2.87 GHz)"""
    import equipoise as eq
    c = dict(family=family, J=1e-9, bc_x="open", bc_y="open", l1=2, l2=1) if family != "kitaev_honeycomb" else dict(family=family, Kx=1e-9, Ky=1e-9, Kz=1e-9, bc_x="open", bc_y="open", l1=2, l2=1)
    c.update(kw); w = np.array([0., 2.87*4.135667696e-3, 1.]); r = eq.run_finite_t_spin_dynamics(eq.SpinModelSpec.from_dict(c), [15.], omegas_meV=w, q_vectors=q, source_sites=(0,), t_max_meV_inv=.16, eta_broadening_meV=.5)
    S = np.asarray(r.sqw_tensor)[0, ..., 1]; assert np.ptp(np.real(np.einsum("aaq->q", S))) < 1e-5*np.real(np.trace(S[..., 0])); return r, float(np.real(np.trace(S[..., 0])))/3

def _vopen_stack(nz, q):
    """The same for free spins on a square lattice of nz layers (2 x 2 sites per layer) that is given only by its site positions"""
    import equipoise as eq
    P = [(float(x), float(y), float(z))[:3 if nz > 1 else 2] for z in range(nz) for x in range(2) for y in range(2)]; w = np.array([0., 2.87*4.135667696e-3, 1.])
    bd = [[i, j, (1e-9*np.eye(3)).tolist()] for i in range(len(P)) for j in range(i) if abs(math.dist(P[i], P[j])-1) < 1e-9]
    r = eq.run_finite_t_spin_dynamics(eq.SpinModelSpec.from_dict({"family": "custom_spin_lattice", "site_positions": P, "custom_bonds": bd, "n_sites": len(P)}), [15.], omegas_meV=w, q_vectors=q, source_sites=(0,), t_max_meV_inv=.16, eta_broadening_meV=.5)
    return r, float(np.real(np.trace(np.asarray(r.sqw_tensor)[0, :, :, 0, 1])))/3

def _vopen_gradient(d, area, dz):
    """Singlet-triplet rate (1/s) of a pair with the transition dipole dz (A) along z above a sheet with S = muB^2/meV per component: 5 gamma^2 mu0^2 dz^2 S/(64 pi d^6 area)"""
    return 5*2.6752218708e8**2*_vopen_MU0**2*(dz*1e-10)**2/(64*math.pi*(d*1e-10)**6)*_vopen_MUB**2*_vopen_HB/_vopen_MEV/(area*1e-20)

def _vopen_bridge(dyn, d, a, known=None, **kw):
    import equipoise as eq
    r, why, w = _vopen_try(lambda: eq.evaluate_defect_relaxometry_and_nmr_bridge(dyn, standoff_distance_angstrom=d, lattice_constant_angstrom=a, nv_axis=(1, 1, 1), wait_times_us=[0., 1.], cw_freqs_MHz=[2870.], **kw), known)
    return (None if r is None else float(r["sensor_stray_field_t1_rate_per_s"][0])), why, w

def _vopen_cycle(nuclei=(), t1=.01, kr=60., up=(8., 70., 50.), down=(2.5, .6, .4), k_exc=None, hf_exc=None, isc=None, dD=1420.):
    """Spin-1 optical cycle (ground, excited, singlet shelf) with my own rates in 1/us, and its 7 x 7 rate matrix without the laser: order g0, g+, g-, e0, e+, e-, s"""
    import equipoise as eq
    ex = {"name": "e", "spin": 1, "zfs_D_MHz": dD, "role": "excited"}
    if hf_exc is not None: ex["hyperfine_MHz"] = hf_exc
    m = eq.OpticalCycleModel(manifolds=[{"name": "g", "spin": 1, "zfs_D_MHz": 2870., "role": "ground"}, ex, {"name": "s", "spin": 0, "role": "metastable"}], nuclei=nuclei,
        transitions=[{"from": "g", "to": "e", "kind": "optical_pump"}, {"from": "e", "to": "g", "kind": "radiative", "rate_per_us": kr}, {"from": "e", "to": "s", "kind": "isc", "rates_by_ms": {0: up[0], 1: up[1], -1: up[2]}, **(isc or {})},
                     {"from": "s", "to": "g", "kind": "isc", "rates_by_ms": {0: down[0], 1: down[1], -1: down[2]}}], relaxation={"t1_rate_per_us": t1, "dephasing_rate_per_us": 1.})
    M = np.zeros((7, 7))
    for i, j, r in [(3+k, k, kr) for k in range(3)] + [(3+k, 6, up[k]) for k in range(3)] + [(6, k, down[k]) for k in range(3)] + [(a, b, t1/3) for k in (1, 2) for a, b in ((0, k), (k, 0))]: M[j, i] += r; M[i, i] -= r
    return m, M

def _vopen_laser(M, las):
    M = M.copy()
    for k in range(3): M[3+k, k] += las; M[k, k] -= las
    return M

def _vopen_rot(a, b, c):
    Rz = lambda t: np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1.]]); return Rz(a)@np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])@Rz(c)

def _vopen_quad(nq, eta, R=None):
    q = np.diag([-.5*nq*(1-eta), -.5*nq*(1+eta), nq]); return q if R is None else R@q@R.T

def _vopen_nuc(s, g, Q, B, cut=.5, thr=.1):
    """Lines (MHz, intensity / strongest, coil average) of a nucleus: H/h = sum Q_ab I_a I_b/3 - g B.I, own diagonalisation"""
    X = _vopen_ops(s); w, v = np.linalg.eigh(sum(Q[a, b]*X[a]@X[b] for a in range(3) for b in range(3))/3-g*sum(B[a]*X[a] for a in range(3))); P = sum(abs(v.conj().T@x@v)**2 for x in X)
    L = sorted((w[j]-w[i], P[i, j]) for i in range(len(w)) for j in range(i+1, len(w)) if w[j]-w[i] > cut); m = max(p for _, p in L); return np.array([[f, p/m] for f, p in L if p > thr*m])

def _vopen_recov(s, g, Q, B, k, t, f=None):
    """1 - M/M0 at t/T1 after saturation of the whole NQR line between the doublets k and k+1, or of the one transition nearest to f: own master equation, field noise equal along x, y, z, 1/T1 = 2 W"""
    X = _vopen_ops(s); w, v = np.linalg.eigh(sum(Q[a, b]*X[a]@X[b] for a in range(3) for b in range(3))/3-g*sum(B[a]*X[a] for a in range(3))); R = sum(abs(v.conj().T@x@v)**2 for x in X); np.fill_diagonal(R, 0); R -= np.diag(R.sum(0))
    d = np.zeros(len(w)); d[2*k:2*k+2] = -1; d[2*k+2:2*k+4] = 1
    if f: i, j = min(((i, j) for j in range(len(w)) for i in range(j)), key=lambda p: abs(w[p[1]]-w[p[0]]-f)); d[:] = 0; d[i], d[j] = -1, 1
    return np.array([d@_vopen_expm(R, x)@d/(d@d) for x in np.atleast_1d(t)])

def _vopen_steady(M):
    n = np.linalg.lstsq(np.vstack([M, np.ones(len(M))]), np.r_[np.zeros(len(M)), 1.], rcond=None)[0]; return n

_vopen_BASE = lambda **k: {"unit": "K", "levels": {"S": {"E": 0., "A_rad": 250., "emits": "R"}, "P": {"E": -70., "A_rad": 900., "emits": "N"}}, "pump": {"S": 1.}, "transfers": [{"from": "S", "to": "P", "law": "one_phonon", "f0": 4e4, "reverse": True}], "observables": {"N/R": "I(N)/I(R)"}, **k}

def _vopen_two(T, d=70., f0=4e4, a=250., b=900.):
    """Generator (1/s) of the levels S, P of _vopen_BASE: one-phonon transfer S to P with energy d (K) and its thermal back transfer, decay rates a and b"""
    n = 1/math.expm1(d/T); return np.array([[-a-f0*(n+1), f0*n], [f0*(n+1), -b-f0*n]])

_vopen_P4 = dict(J_cm_inv=-6.95, j_cm_inv=.1, D1_cm_inv=-.19, E0_cm_inv=14398.99, Delta_2E_cm_inv=29., J_a_cm_inv=27.99, J_c_cm_inv=-58.49, V_res_cm_inv=55.56, V_res_x_cm_inv=33.65, Dg_exc_cm_inv=-.19)

_vopen_P3 = dict(J_cm_inv=11.6, j_cm_inv=.12, D1_cm_inv=-.19, E0_cm_inv=14257.21, Delta_2E_cm_inv=29., J_a_cm_inv=-53.97, J_c_cm_inv=-6.27, V_res_cm_inv=7.01, V_res_x_cm_inv=-28.48, Dg_exc_cm_inv=-.19)

def _vopen_pair(p):
    """Cr-Cr pair with the parameters p (1/cm): 16 ground and 32 excited energies, and the exchange-dipole strength of each excited state (5/3 for total spin 1, 3 for spin 2)"""
    k = np.kron; G = _vopen_ops(1.5); E = _vopen_ops(.5); I2, I4 = np.eye(2), np.eye(4); d = sum(k(a, a) for a in G); D = G[2]@G[2]-1.25*I4; T = lambda a, b, c: k(k(a, b), c); x = sum(T(I2, a, b) for a, b in zip(E, G)); tx = T(E[0], I2, I4)
    g = np.linalg.eigvalsh(p["J_cm_inv"]*d+p["j_cm_inv"]*d@d+p["D1_cm_inv"]*(k(D, I4)+k(I4, D)))
    h = p["E0_cm_inv"]*np.eye(16)+2*p["Delta_2E_cm_inv"]*T(E[2], E[2], I4)+(p["J_a_cm_inv"]*np.eye(16)+p["J_c_cm_inv"]*tx)@x+p["Dg_exc_cm_inv"]*T(I2, I2, D); v = p["V_res_cm_inv"]*np.eye(16)+p["V_res_x_cm_inv"]*tx
    w, u = np.linalg.eigh(np.block([[h, v], [v, h]])); s2 = np.real(np.einsum("in,ij,jn->n", u.conj(), k(I2, 2*x+4.5*np.eye(16)), u)); q = (s2-2)/4; return g, w, 5/3*(1-q)+3*q

_vopen_KB = .695034800   # 1/cm per K

@check("V16-221", "mean-field engine matched to the KMC network, zero strain, very fast transfer: thermal equilibrium of all ions and pairs, I = N g exp(-E/T) A Z, with the partition functions Z = Z_excited/Z_ground (1 at T = 0) of my own pair Hamiltonians and the given radiative rates")
def _():
    from equipoise import excitation_kmc as ek, ruby_pair as rp
    rng = _vopen_rng(23); out = []; ok = True; T = np.array([50., 120., 250.]); f7 = {"N1": rp.RubyPairSpec(pair_type="3nn", **_vopen_P3), "N2": rp.RubyPairSpec(pair_type="4nn", **_vopen_P4)}
    def z(p, t):
        Z = lambda e: np.exp(-(e-e[0])/_vopen_KB/t).sum()/np.sum(e-e[0] < 1e-3); g, w, _s = _vopen_pair(p); return Z(w)/Z(g)
    for nm, hooks, a1, a2 in (("no pair models", None, 770., 900.), ("pair models", f7, 770., 900.), ("pair models, other rates", f7, 1540., 450.), ("pair model for N2 only", {"N2": f7["N2"]}, float(rng.uniform(400, 1500)), float(rng.uniform(400, 1500)))):
        sp = ek.ExcitationKMCSpec(supercell=(9, 9, 3), concentration=.03, strain_sigma_K=0., C6_A6_per_s=1e16, n_realizations=1, A_rad_N1_per_s=a1, A_rad_N2_per_s=a2, f7_excited_models=hooks); net = ek.build_excitation_network(sp, realization_seed=5); n = {c: list(net.node_channels).count(c) for c in ("R", "N1", "N2")}
        e, pm = ek.build_matched_mean_field_f9_engine([net]); r = e.solve_steady_state(T, pm)["observables"]
        for key, c, D, A, p in (("N1/R", "N1", 140., a1, _vopen_P3), ("N2/R", "N2", 100., a2, _vopen_P4)):
            q = np.array([n[c]*A*math.exp(D/t)*(z(p, t) if hooks and c in hooks else 1.)/(n["R"]*300.*(1+math.exp(-41.7/t))) for t in T]); x = np.asarray(r[key])/q; ok &= np.abs(x-1).max() < .02; out.append(f"{nm}, {key}: {x.round(2)}")
    return ok, "engine / equilibrium at 50, 120, 250 K: " + "; ".join(out)

@check("V16-222", "share of the pair emission inside a window above the lowest level, from the levels exported to the rate engine: Boltzmann average of my own 32-level pair Hamiltonian with the exchange-dipole strengths 5/3 (total spin 1) and 3 (total spin 2)")
def _():
    from equipoise import open_system as osy, ruby_pair as rp
    rng = _vopen_rng(24); out = []; ok = True; T = np.array([5., 77., 200.])
    for nm, p, win in (("4nn", _vopen_P4, 2.), ("3nn", _vopen_P3, 60.), ("4nn", _vopen_P4, round(float(rng.uniform(46, 70)), 1))):
        m = rp.RubyPairModel(rp.RubyPairSpec(pair_type=nm, **p)); g, w, s = _vopen_pair(p); f = lambda t: (lambda b: (b*(w-w[0] <= win)).sum()/b.sum())(s*np.exp(-(w-w[0])/_vopen_KB/t)); e = np.array([f(t) for t in T])
        lv = m.to_rate_engine_excited_manifold(base_energy_expr="0", A_rad_per_s=900., zpl_channel="Z", hot_channel="H", zpl_window_cm_inv=win, energy_unit="K"); I = osy.RateEquationEngine({"unit": "K", "levels": {"P": {"manifold": lv}}, "pump": {"P": 1.}, "observables": {"Z/P": "I(Z)/P(P)", "H/P": "I(H)/P(P)"}}).solve_steady_state(T)["observables"]
        x = np.asarray(I["Z/P"])/(np.asarray(I["Z/P"])+np.asarray(I["H/P"])); ok &= np.abs(x/e-1).max() < .02; out.append(f"{nm}, window {win} 1/cm: {x.round(4)} (exact {e.round(4)})")
    return ok, "at 5, 77, 200 K: " + "; ".join(out)

@check("V16-223", "excited levels and N lines of the two pairs that give the N lines of ruby, Kisliuk, Chang, Scott and Pryce, Phys. Rev. 184, 367 (1969), Table I: third neighbours, five lowest states 14233.1 to 14234.2 1/cm, then eight triplets 14341.8 to 14387.5, N1 at 704.1 nm; fourth neighbours (control), lowest state 14299.2 1/cm, N2 at 700.9 nm")
def _():
    from equipoise import ruby_pair as rp
    out = []; ok = True; ref = np.array([14341.8, 14344.2, 14363.2, 14365.5, 14378.5, 14380.9, 14385.2, 14387.5])
    for nm, line in (("4nn", 700.9), ("3nn", 704.1)):
        m = rp.RubyPairModel(nm); s = m.solve(); a = np.sort(np.asarray(s["excited_evals_cm_inv"]))-np.min(s["ground_evals_cm_inv"]); Z = [np.exp(-(a-a[0])/_vopen_KB/T).sum() for T in (4.2, 5.)]; l = max(m.n_transitions(temperature_K=4.2), key=lambda d: d["emission_intensity"])["wavelength_nm"]; ok &= abs(l-line) < .15
        if nm == "4nn": ok &= abs(a[0]-14299.2) < 1; out.append(f"fourth neighbours: lowest {a[0]:.1f}, line {l:.2f} nm"); continue
        zl = [1+4*math.exp(-1.1/_vopen_KB/T) for T in (4.2, 5.)]; far = max(np.abs(a-r).min() for r in ref); ok &= np.ptp(a[:5]) < 2.2 and abs(a[:5].mean()-14233.65) < 1.5 and far < 3 and all(x < z < 5.2 for x, z in zip(zl, Z))
        out.append(f"third neighbours: lowest {a[:5].round(1)}, spread {np.ptp(a[:5]):.1f} (measured 1.1), triplets off by up to {far:.1f}, line {l:.2f} nm, partition function at 4.2 K {Z[0]:.2f} (measured levels: {zl[0]:.1f} to 5.0)")
    return ok, "; ".join(out)

@check("V16-224", "standard error of an emission ratio: my own scatter of 6 independent runs with other seeds; a run with a single network cannot give the error 0 (nan, inf or a warning ok), the error of 4 networks must be finite and above 0")
def _():
    from equipoise import excitation_kmc as ek
    out = []; ok = True; known = set(); T = [60., 100.]; k = dict(supercell=(8, 8, 3), concentration=.03, n_walkers_per_realization=1000, normalize_at_K=None); ch = "N2/R"
    S = np.array([ek.run_excitation_migration_kmc(ek.ExcitationKMCSpec(**k, n_realizations=1, seed=s), T)["ratios_mean"][ch] for s in range(1, 7)]); sd = S.std(0, ddof=1)
    for nr, cr in ((4, .03), (1, .03), (1, .05)):
        r, why, w = _vopen_try(lambda: ek.run_excitation_migration_kmc(ek.ExcitationKMCSpec(**{**k, "concentration": cr}, n_realizations=nr, seed=16), T), known); se = np.array([1.]) if r is None else np.asarray(r["ratios_se"][ch], float); ok &= bool((se > 0).all() and np.isfinite(se).all()) if nr > 1 else (r is None or bool(w) or bool(np.all(~(se == 0)))); out.append(f"{nr} network(s), concentration {cr}: "+(why if r is None else f"{ch} {np.round(r['ratios_mean'][ch], 3)} +- {se.round(3)}"))
    return ok, "; ".join(out)+f"; scatter of single networks (0.03): {sd.round(3)}"

@check("V16-225", "excitations pumped at rate P, all decay rates A equal, no pair loss: the mean number is P/A exactly, whatever the network; if the limit max_simultaneous_excitations cuts it, a warning is needed (warning ok; control: P/A far below the limit)")
def _():
    from equipoise import excitation_kmc as ek
    rng = _vopen_rng(25); out = []; ok = True; known = set(); base = None; A = 1000.; sp = dict(supercell=(8, 8, 3), concentration=.05, n_realizations=2, C6_A6_per_s=1e3, **{f"A_rad_{c}_per_s": A for c in ("R", "N1", "N2", "cluster")})
    for M, kw in ((2., {}), (20., dict(max_simultaneous_excitations=8)), (100., {}), (float(rng.uniform(25, 40)), dict(max_simultaneous_excitations=16))):
        r, why, w = _vopen_try(lambda: ek.run_interacting_excitation_kmc(ek.ExcitationKMCSpec(**sp), [60.], pump_rates_per_s=[M*A], on_site_auger_rate_per_s=0., remote_auger_rate_per_s=0., saturable_ground=False, n_events=1500, burn_in_events=700, **kw), known)
        x = np.nan if r is None else float(r["mean_simultaneous_excitations"][0, 0]); fl = {} if r is None else {k: str(r[k]) for k in r if any(z in k for z in ("limit", "cap_", "satur", "warn")) and np.any(r[k])}; base = fl if base is None else base; told = r is None or bool(w) or any(k not in base for k in fl); ok &= abs(x/M-1) < .3 or (told and M > 10); out.append(f"P/A = {M:.0f}, limit {kw.get('max_simultaneous_excitations', 'default')}: mean {x:.1f}"+(" (told)" if told else ""))
    return ok, "; ".join(out)

@check("V16-226", "transfer rate between two Cr ions in a small periodic cell (a = 4.76 A, c = 12.99 A): my own sum of C6/r^6 over all periodic images inside the cutoff radius (warning or refusal ok when the cutoff is larger than half the cell; control: large cell)")
def _():
    from equipoise import excitation_kmc as ek
    rng = _vopen_rng(27); out = []; ok = True; known = set(); one = lambda r: (r.edge_src < r.edge_dst) & ~r.node_is_trap[r.edge_src] & ~r.node_is_trap[r.edge_dst]
    for sc, cut, x in (((9, 9, 3), 14., .006), ((3, 3, 1), 14., .05), ((2, 2, 1), 12., .08), ((4, 4, 1), 14., .03)):
        for _t in range(40):   # first random network with an edge between two single ions
            r, why, w = _vopen_try(lambda: ek.build_excitation_network(ek.ExcitationKMCSpec(supercell=sc, concentration=x, cutoff_radius_A=cut, C6_A6_per_s=1e8), realization_seed=int(rng.integers(10**6))), known)
            if r is None or w or one(r).any(): break
        if r is None or w: ok &= sc[0] < 9; out.append(f"{sc}: refused or warned"); continue
        L = np.array([[4.76, 0, 0], [-2.38, 4.76*3**.5/2, 0], [0, 0, 12.99]])*np.array(sc)[:, None]; N = np.array([(i, j, k) for i in range(-4, 5) for j in range(-4, 5) for k in range(-3, 4)])@L; m = one(r); own = []
        for d in r.node_positions_A[r.edge_dst[m]]-r.node_positions_A[r.edge_src[m]]: q = np.linalg.norm(d+N, axis=1); own.append((1e8/q[q <= cut]**6).sum())
        v = r.edge_base_rate_per_s[m].sum()/sum(own) if own else np.nan; ok &= abs(v-1) < .03; out.append(f"{sc}, cutoff {cut:.0f} A, {len(own)} pairs: {v:.3f}")
    return ok, "package / own sum: " + "; ".join(out)

@check("V16-227", "thermal factor of a Cr pair as acceptor: floor + (1 - floor) x occupation of total spin 1 and 2 in the levels J x + j x^2, x = S1.S2; if the floor is given as a name and this name has no value, an error is needed (refusal or warning ok)")
def _():
    from equipoise import ruby_pair as rp
    out = []; ok = True; known = set()
    for nm, p, name, prm, T in (("3nn", _vopen_P3, "c0", {"c0": .3}, 4.2), ("3nn", _vopen_P3, "c0", {}, 4.2), ("4nn", _vopen_P4, "floor_N2", {"floor_N1": .4}, 20.)):
        f = prm.get(name); x, k = p["J_cm_inv"], p["j_cm_inv"]; E = {s: x*c+k*c*c for s, c in ((s, (s*(s+1)-7.5)/2) for s in range(4))}; w = {s: (2*s+1)*math.exp(-(E[s]-min(E.values()))/_vopen_KB/T) for s in E}; P = (w[1]+w[2])/sum(w.values())
        def run():
            try: return rp.RubyPairModel(rp.RubyPairSpec(pair_type=nm, **p)).acceptor_thermal_factor_callable(floor=name)(T, prm)
            except KeyError as e: raise ValueError(f"no value for {e}")
        r, why, wn = _vopen_try(run, known)
        ok &= (r is not None and abs(r-(f+(1-f)*P)) < .02) if f is not None else (r is None or bool(wn)); out.append(f"{nm}, {T} K, floor '{name}' with {prm}: "+("refused" if r is None else f"{r:.3f}")+(f" (exact {f+(1-f)*P:.3f})" if f is not None else f" (occupation alone {P:.3f})"))
    return ok, "; ".join(out)

@check("V16-228", "a migration run written with to_dict, sent through JSON and read back is the same run: the emission ratios must be equal, also when the pair models are given as objects or dictionaries (refusal in to_dict ok; control: pair names)")
def _():
    import json
    from equipoise import excitation_kmc as ek, ruby_pair as rp
    out = []; ok = True; run = lambda s: np.asarray(ek.run_excitation_migration_kmc(s, [40., 120.])["ratios_mean"]["N2/R"])
    for nm, m in (("names", {"N1": "3nn", "N2": "4nn"}), ("objects", {"N2": rp.RubyPairSpec(pair_type="4nn", **_vopen_P4)}), ("dictionaries", {"N1": {"pair_type": "3nn", "J_cm_inv": 9.}, "N2": {"pair_type": "4nn"}})):
        sp = ek.ExcitationKMCSpec(supercell=(8, 8, 3), concentration=.03, n_realizations=2, n_walkers_per_realization=200, normalize_at_K=None, f7_excited_models=m, f7_acceptor_models=m); a = run(sp); d, why, w = _vopen_try(lambda: json.loads(json.dumps(sp.to_dict())))
        if d is None: ok &= nm != "names"; out.append(f"{nm}: to_dict refused"); continue
        b, why, w = _vopen_try(lambda: run(ek.ExcitationKMCSpec(**{k: v for k, v in d.items() if v is not None}, normalize_at_K=None))); ok &= b is not None and np.allclose(a, b, rtol=1e-9, atol=0); out.append(f"{nm}: {a.round(3)}, after reading back "+(why if b is None else f"{b.round(3)}"))
    return ok, "; ".join(out)

@check("V16-229", "NMR spectrum of a magnetisation plateau with zero hyperfine field = lines of the bare nucleus at 9 T (own diagonalisation with the same field-gradient tensor, gyromagnetic ratio and Knight shift)")
def _():
    import equipoise as eq
    rng = _vopen_rng(8); out = []; ok = True; spec = eq.SpinModelSpec(family="triangular_2d", l1=3, l2=3, J=1., bc_x="periodic", bc_y="periodic"); R = _vopen_rot(.4, 1.1, -.7); K = np.diag([0, 0, .02]); e = float(rng.uniform(1.6, 2.6))
    for nm, iso, s, g, kw, Q, k in (("23Na, eta 0.3", "23Na", 1.5, 11.262, dict(nu_Q_MHz=1., eta=.3), _vopen_quad(1., .3), 0), ("23Na, fixed axes, eta 2", "23Na", 1.5, 11.262, dict(nu_Q_MHz=1., eta=2.), _vopen_quad(1., 2.), 0), (f"23Na, eta {e:.2f}", "23Na", 1.5, 11.262, dict(nu_Q_MHz=1.2, eta=e), _vopen_quad(1.2, e), 0),
            ("27Al, rotated tensor", "27Al", 2.5, 11.0943, dict(nu_Q_MHz=1., eta=.3, efg_rotation=R), _vopen_quad(1., .3, R), 0), ("23Na, own gamma", "23Na", 1.5, 10., dict(nu_Q_MHz=1., gamma_MHz_per_T_override=10.), _vopen_quad(1., 0), 0), ("23Na, Knight shift 2 % along z", "23Na", 1.5, 11.262, dict(nu_Q_MHz=1., knight_shift_tensor=K), _vopen_quad(1., 0), .02)):
        L = _vopen_nuc(s, g, Q, (0, 0, 9*(1+k)), 60., .3)[:, 0]; x = np.linspace(L.min()-6, L.max()+6, 6001)
        r, why, _w = _vopen_try(lambda: eq.NMRProbe(iso, **kw).simulate_plateau_spectrum(spec, b_ext_T=9., hyperfine_T_per_muB=0., fwhm_MHz=.04, freqs_MHz=x))
        if r is None: out.append(f"{nm}: {why}"); ok = False; continue
        y = np.asarray(r["intensity"], float); i = np.where((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (y[1:-1] > .2*y.max()))[0]+1; p = x[i]; d = max([np.abs(p-f).min() if len(p) else np.inf for f in L]+[np.abs(L-f).min() for f in p]); ok &= d < .06
        out.append(f"{nm}: outer lines {p.min():.2f}, {p.max():.2f} (exact {L.min():.2f}, {L.max():.2f})" if len(p) else f"{nm}: no line")
    return ok, "MHz; " + "; ".join(out)

@check("V16-230", "internal field from the noise-free NQR lines of a known field with free direction: the field that made the lines (own diagonalisation) must come back within 2 %, or a warning, a flag or a list of other fields must say that the answer is not unique or not converged (not for the first field, whose answer is unique up to the symmetry of the tensor)")
def _():
    import equipoise as eq
    import re
    rng = _vopen_rng(9); out = []; ok = True; known = set(); base = None
    for iso, s, nq, eta, B, u, thr in (("139La", 3.5, 6., .3, .6, (.3, -.5, .81), .021), ("63Cu", 1.5, 20., .2, .125, (.52, .21, -.83), .021), ("75As", 1.5, 12., .1, 1.786, (.31, -.19, -.93), .021), ("139La", 3.5, 6., .3, .203, (-.01, -.56, .83), .021), ("75As", 1.5, 12., .1, 2.119, (-.82, -.56, .06), .1), ("63Cu", 1.5, 20., .2, float(rng.uniform(.08, 2.5)), rng.normal(size=3), .021)):
        u = np.array(u)/np.linalg.norm(u); L = _vopen_nuc(s, 9., _vopen_quad(nq, eta), B*u, .5, thr)[:, 0]
        r, why, w = _vopen_try(lambda: eq.fit_nqr_internal_field(L, isotope=iso, nu_Q_MHz=nq, eta_fixed=eta, field_bounds_T=(0, 5), min_freq_MHz=.5, gamma_MHz_per_T_override=9.), known)
        fl = {} if r is None else {k: str(r[k]) for k in r if any(t in k.lower() for t in ("ambig", "altern", "warn", "uniq", "converg"))}; base = fl if base is None else base; good = r is not None and abs(r["field_T"]/B-1) < .02   # base: what the first field gives
        num = lambda v: [float(x) for x in re.findall(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?", v)]; told = bool(w) or r is None or any(v != base.get(k) and (not num(v) or any(abs(x/B-1) < .02 for x in num(v))) for k, v in fl.items())
        ok &= good or (told and B != .6); out.append(f"{iso} {B:.3f} T, {len(L)} lines: "+(why if r is None else f"{r['field_T']:.3f} T, rms {r['rms_freq_error_MHz']:.3f} MHz"+(" (told)" if told else "")))
    return ok, "; ".join(out)

@check("V16-231", "stretched-exponential T2 fits of 40 simulated decays with known noise: T2 and beta may lie more than 3 quoted errors from the true value in at most 10 % of the fits (0.3 % expected), no error may be 0, and the typical quoted error may not exceed 2.5 times the scatter of the fits")
def _():
    import equipoise as eq
    rng = _vopen_rng(11); out = []; ok = True
    for T2, be, noise in ((3e-4, 1.3, .02), (3e-4, 1.3, .005), (2e-3, float(rng.uniform(.7, 1.6)), .01)):
        x = np.linspace(.05, 2.5, 30)*T2; F = [eq.fit_nmr_t2_decay(x, 2*np.exp(-(x/T2)**be)+2*noise*rng.normal(size=30)) for _ in range(40)]
        D = np.array([[f["stretched_T2"]-T2, f["stretched_beta"]-be] for f in F]); E = np.array([[f["stretched_T2_err"], f["stretched_beta_err"]] for f in F]); bad = (~(np.abs(D) <= 3*E)).mean(0); zero = int((~(E > 0)).any(1).sum()); q = np.median(E, 0)/(1.4826*np.median(np.abs(D), 0)+1e-300); ok &= bad.max() <= .1 and zero == 0 and bool(np.all(q < 2.5))
        out.append(f"beta {be:.2f}, noise {noise}: T2 {bad[0]*100:.0f} %, beta {bad[1]*100:.0f} % outside, error 0 in {zero} of 40, error / scatter {q[0]:.2f}, {q[1]:.2f}")
    return ok, "; ".join(out)

@check("V16-232", "standard error of the width of a log-normal T1 distribution: my own covariance s^2 (J^T J)^-1 of the four fitted parameters at the fitted point, within a factor of two (a draw whose fitted width is below 0.3 is replaced)")
def _():
    import equipoise as eq
    rng = _vopen_rng(10); out = []; ok = True; z, h = np.polynomial.hermite.hermgauss(48); M = {3.5: ((1, 1/84), (6, 3/44), (15, 75/364), (28, 1225/1716)), 1.5: ((1, .1), (6, .9)), .5: ((1, 1.),)}
    for s, sg, noise in ((1.5, .6, .006), (3.5, .6, .05), (1.5, .7, .06), (float(rng.choice([.5, 1.5])), float(rng.uniform(.6, .8)), .06)):
        t = np.geomspace(3e-3, 8., 48)/(1 if s < 1 else 3); g = lambda k, q: sum(a*np.exp(-np.outer(t*k*m, np.exp(math.sqrt(2)*q*z)))@h for m, a in M[s])/math.sqrt(math.pi)
        for _i in range(5):
            y = 1-1.8*g(1., sg)+noise*rng.normal(size=48); r = eq.fit_nmr_t1_recovery(t, y, modes=M[s], fit_lognormal_sigma=True)
            if r["lognormal_sigma"] > .3: break
        k, q, c = 1/r["T1_s"], max(r["lognormal_sigma"], .05), r["amplitude_c"]
        J = np.stack([np.ones(48), -g(k, q), -c*(g(k*1.001, q)-g(k*.999, q))/.002, -c*(g(k, q+.002)-g(k, q-.002))/.004], 1); e = math.sqrt(np.linalg.inv(J.T@J)[3, 3]*np.sum((y-r["fitted_signal"])**2)/44); p = float(np.mean(r["lognormal_sigma_err_asym"])); x = p/e
        ok &= .5 < x < 2 and abs(q-sg) < 5*e; out.append(f"I = {s}, width {sg:.2f}, noise {noise}: {p:.3f} (exact {e:.3f})")
    return ok, "quoted error of the width: " + "; ".join(out)

@check("V16-233", "T2 fit of a trace that does not decay within the noise: T2 has no upper limit, so the error may not be 0 or small against T2 (inf, nan or a warning ok); ordinary decay: own covariance")
def _():
    import equipoise as eq
    rng = _vopen_rng(13); out = []; ok = True; known = set()
    for T2, tm, up, noise in ((1e-3, 2e-3, 0, .02), (1e-3, 4e-5, .02, .01), (5., .1, .05, .02), (2., .05, float(rng.uniform(.04, .1)), .02)):
        x = np.linspace(tm/12, tm, 12); y = np.exp(-x/T2)*(1+up*x/tm)+noise*np.where(np.arange(12)%2, 1, -1)*(1-2*(up > 0)); k = np.linalg.lstsq(np.stack([np.ones(12), -x], 1), np.log(y), rcond=None)[0][1]
        r, why, w = _vopen_try(lambda: eq.fit_nmr_t2_decay(x, y), known); T, e = (np.nan, np.nan) if r is None else (r["single_exp_T2"], r["single_exp_T2_err"])
        if up == 0:
            E = np.exp(-x/T); a = E@y/(E@E); J = np.stack([E, a*x*E/T**2], 1); s = math.sqrt(np.linalg.inv(J.T@J)[1, 1]*np.sum((y-a*E)**2)/10); ok &= abs(e/s-1) < .1; out.append(f"decay to 2 T2: {T*1e3:.3f} +- {e*1e3:.3f} ms (exact error {s*1e3:.3f})")
        else: ok &= bool(w) or r is None or not e < .3*T; out.append(f"window {tm:g} s, logarithmic slope {-k:+.3g}/s: T2 = {T:.3g} s, error {e:.3g}"+(" (warned)" if w else ""))
    return ok, "; ".join(out)

@check("V16-234", "principal axes of a field-gradient tensor that is given together with a rotation matrix: V_zz axis of R q R^T, which must also be the tensor that gives the simulated lines (own diagonalisation)")
def _():
    import equipoise as eq
    rng = _vopen_rng(7); out = []; ok = True
    for iso, s, nq, eta, an, mode in (("23Na", 1.5, .5, .3, (.4, 1.1, -.7), "R q R^T given directly"), ("23Na", 1.5, .5, .3, (.4, 1.1, -.7), "tensor + rotation"), ("139La", 3.5, 4., .1, (2., .6, .3), "tensor + rotation"), ("63Cu", 1.5, -9., .5, tuple(rng.uniform(.4, 1.2, 3)), "tensor + rotation")):
        R = _vopen_rot(*an); q = _vopen_quad(nq, eta); Q = R@q@R.T
        p = eq.NMRProbe(iso, nu_Q_tensor_MHz=Q, gamma_MHz_per_T_override=10.) if "directly" in mode else eq.NMRProbe(iso, nu_Q_tensor_MHz=q, efg_rotation=R, gamma_MHz_per_T_override=10.)
        c = p.canonicalize_efg(); z = np.asarray(c["R_pas_so3"])[:, 2]; L = _vopen_nuc(s, 10., Q, (0, 0, 9.), 40., .3)[:, 0]; f = np.array([t["freq_MHz"] for t in p.transitions(b_ext_T=(0, 0, 9.))]); a = math.degrees(math.acos(min(1., abs(z@R[:, 2])))); dl = max(np.abs(f-x).min() for x in L)
        ok &= a < .1 and dl < 1e-3 and abs(c["eta_Q"]-eta) < 1e-6; out.append(f"{iso}, {mode}: V_zz axis off by {a:.1f} deg, lines at 9 T off by {dl:.4f} MHz")
    return ok, "; ".join(out)

@check("V16-235", "field-swept spectrum of a spin 1/2 with one line: the integral over the field and the number of resonances may not depend on where the line sits in the window, its two ends included (own line position freq/gamma, area of the control)")
def _():
    import equipoise as eq
    rng = _vopen_rng(28); out = []; ok = True; A0 = None
    for nm, g, f, lo, hi, n, u in (("line beside a search point", 8., 8.1, .5, 1.5, 101, (0, 0, 1)), ("line in the middle", 8., 8., .5, 1.5, 101, (0, 0, 1)), ("line at 3/4", 8., 10., .5, 1.5, 133, (0, 0, 1)), ("line on the lower end", 8., 4., .5, 1.5, 101, (0, 0, 1)), ("line on the upper end", 8., 12., .5, 1.5, 101, (0, 0, 1)), ("along x", 8., 8.*(1+int(rng.integers(1, 8))/16), 1., 2., 133, (1, 0, 0))):
        b = np.linspace(lo, hi, n); r = eq.LocalSpinResonanceSystem(.5, mode="nmr", gamma_MHz_per_T=g).field_swept_spectrum(f, b, direction=u, fwhm_T=.05); y = np.asarray(r["intensity"]); w = .025/math.pi/((b-f/g)**2+.025**2)
        a = float(y@w/(w@w)); A0 = A0 or a; k = len(r["resonances"]); ok &= abs(a/A0-1) < .02 and k == 1; out.append(f"{nm} ({f/g:.4f} T): {k} resonance(s), intensity {a/A0:.3f}")
    return ok, "; ".join(out)+" (exact 1 and 1.000)"

@check("V16-236", "NQR line names: a spin I has I - 1/2 (half-integer I) lines, so the fourth line of spin 9/2 and the lines of other spins must be fitted (T1 of a decay made with my own master equation) and lines or spins that do not exist must be refused (refusal ok); a spread of eta must widen the line of a tensor input as my own average says")
def _():
    import equipoise as eq
    out = []; ok = True; known = set(); k2 = set(); t = np.geomspace(.003, 3, 40)
    for iso, s, k, nm, T1 in (("63Cu", 1.5, 0, "nqr_1nuQ", .02), ("139La", 3.5, 1, "nqr_2nuQ", .02), ("139La", 3.5, 2, "nqr_3nuQ", .1), ("93Nb", 4.5, 3, "nqr_4nuQ", .02), ("209Bi", 4.5, 3, "nqr_4nuQ", .5)):
        r, why, _w = _vopen_try(lambda: eq.fit_nmr_t1_recovery(t*T1, 1-1.9*_vopen_recov(s, 10., _vopen_quad(8., 0.), (0, 0, 0), k, t), isotope=iso, resonance_type=nm), known); x = np.nan if r is None else r["T1_s"]/T1; ok &= abs(x-1) < .01; out.append(f"{iso} {nm}: "+(why if r is None else f"T1/true {x:.3f}"))
    y = 1-np.exp(-3*t)
    for kw in (dict(spin=1.5, resonance_type="nqr_3nuQ"), dict(isotope="63Cu", resonance_type="nqr_2nuQ"), dict(spin=.5, resonance_type="nqr"), dict(spin=2.5, resonance_type="nqr_3nuQ")):
        r, why, w = _vopen_try(lambda: eq.fit_nmr_t1_recovery(t, y, **kw), known); ok &= r is None or bool(w); out.append(f"{kw}: "+("refused" if r is None else "warned" if w else f"accepted, T1 {r['T1_s']:.2f}"))
    f = np.linspace(12, 32, 2001); z = np.linspace(-3, 3, 11); W = np.exp(-z*z/2); W /= W.sum()
    for how in ("scalar", "tensor"):
        r, why, w = _vopen_try(lambda: eq.simulate_nqr_internal_field_spectrum(f, spin=1.5, gamma_MHz_per_T=10., eta_sigma=.2, lineshape="gaussian", fwhm_MHz=.3, **(dict(nu_Q_MHz=20., eta_fixed=.5) if how == "scalar" else dict(nu_Q_tensor_MHz=_vopen_quad(20., .5)))), k2)
        c = 20*np.sqrt(1+(.5+.2*z)**2/3); e = math.sqrt(W@(c-W@c)**2+.1274**2); I = None if r is None else np.asarray(r["intensity"]); x = np.nan if r is None else math.sqrt(I@(f-I@f/I.sum())**2/I.sum())
        ok &= abs(x/e-1) < .1 or (how == "tensor" and (r is None or bool(w))); out.append(f"eta spread 0.2 with {how} input: "+(why if r is None else f"rms width {x:.2f} MHz (exact {e:.2f})"))
    return ok, "; ".join(out)

@check("V16-237", "recovery curve of an NQR line in a weak field (splitting of at most a few kHz, far below a line width): the pulse saturates all four transitions between the two doublets as in zero field, own master equation; control: 0.1 T (splitting 0.4 MHz and more), only one transition saturated")
def _():
    import equipoise as eq
    rng = _vopen_rng(12); out = []; ok = True; t = np.array([.05, .2, .6])
    for s, g, nq, eta, k, B in ((1.5, 4.17, 30., .4, 0, (0, 0, 0)), (1.5, 4.17, 30., .4, 0, (5e-5, 0, 0)), (2.5, 11.1, 5., .2, 0, (1e-4, 0, 0)), (3.5, 6., 4., .3, 0, tuple(1e-4*v for v in rng.uniform(.5, 1, 3))), (1.5, 4.17, 30., .4, 0, (0, 0, .1))):
        Q = _vopen_quad(nq, eta); X = _vopen_ops(s); w = np.linalg.eigvalsh(sum(Q[a, a]*X[a]@X[a] for a in range(3))/3-(g*B[2]*X[2] if B[2] > .01 else 0)); one = B[2] > .01; m = eq.LocalSpinResonanceSystem(s, mode="nmr", gamma_MHz_per_T=g, nu_Q_MHz=nq, eta=eta).spin_lattice_relaxation_modes(b_ext_T=B, target_freq_MHz=float(w[2*k+2]-w[2*k]))["modes"]
        y = np.array([sum(a["weight"]*math.exp(-a["rate_multiplier"]*x) for a in m) for x in t]); e = _vopen_recov(s, g, Q, B, k, t, float(w[2*k+2]-w[2*k]) if one else None); d = np.abs(y-e).max(); ok &= d < .01; out.append(f"I = {s}, {1e6*np.linalg.norm(B):.0f} uT: {y.round(3)} (exact {e.round(3)})")
    return ok, "1 - M/M0 at t/T1 = 0.05, 0.2, 0.6: " + "; ".join(out)

@check("V16-238", "default pi pulse and Hahn echo on resonance (weak pulse, no relaxation): the Rabi frequency on a line is R times 2|<e|n.S|g>| from my own spin matrices; if two lines from one starting level lie at the same frequency, the squares of their Rabi frequencies add; so the pulse must empty the starting level completely and the echo at time 0 must return it")
def _():
    from equipoise import pulsed_odmr as po
    rng = _vopen_rng(14); out = []; ok = True; kw = dict(init_duration_us=0., readout_duration_us=0., include_reference_window=False); g = 2*13.99624493; c45 = (.5**.5, 0, .5**.5); a = float(rng.uniform(35, 65)); D = float(rng.uniform(150, 400)); E = float(rng.uniform(30, 90)); X = (1., 0, 0)
    for nm, sp, c, coil, f, k0, want in (("S 1/2", .5, dict(larmor_MHz=2500.), X, 2500., 0, (0, 1)), ("S 1, D 2870, 5 mT", 1., dict(larmor_MHz=5*g, zfs_D_MHz=2870.), X, 2870+5*g, 1, (1, 0, 0)), ("the same, coil 45 deg from z", 1., dict(larmor_MHz=5*g, zfs_D_MHz=2870.), c45, 2870+5*g, 1, (1, 0, 0)), (f"the same, coil {a:.0f} deg from z", 1., dict(larmor_MHz=5*g, zfs_D_MHz=2870.), (math.sin(math.radians(a)), 0, math.cos(math.radians(a))), 2870-5*g, 1, (0, 0, 1)),
            ("S 1, D 2870, no field", 1., dict(larmor_MHz=0., zfs_D_MHz=2870.), X, 2870., 1, (.5, 0, .5)), (f"S 1, D 3479, E {E:.0f}, no field", 1., dict(larmor_MHz=0., zfs_D_MHz=3479., zfs_E_MHz=E), X, 3479+E, 1, (.5, 0, .5)), ("S 1, D 0", 1., dict(larmor_MHz=2500.), X, 2500., 0, (0, 0, 1)), (f"S 3/2, D {D:.0f}, line 3/2 - 1/2", 1.5, dict(larmor_MHz=2500., zfs_D_MHz=D), X, 2500+2*D, 0, (0, 1, 0, 0)), (f"S 3/2, D {D:.0f}, line 1/2 - -1/2", 1.5, dict(larmor_MHz=2500., zfs_D_MHz=D), X, 2500., 1, (0, 0, 1, 0))):
        cy, B = po.build_isolated_spin_cycle(spin=sp, **c); r = np.zeros((len(want),)*2, complex); r[k0, k0] = 1; o = dict(b_ext_T=B, initial_rho=r, coil_direction=coil); R = 2. if sp > 1 else 5.
        p = po.run_pulsed_protocol(cy, po.build_pulsed_odmr_protocol([f], mw_rabi_MHz=R, **kw), **o)["ground_spin_populations"][0]; h = po.run_pulsed_protocol(cy, po.build_hahn_echo_protocol([1e-9], mw_freq_MHz=f, mw_rabi_MHz=R, **kw), **o)["ground_spin_populations"][0][k0]
        ok &= np.abs(p-want).max() < .02 and h > .98; out.append(f"{nm}: {p.round(3)} (exact {np.array(want)}), echo {h:.3f}")
    return ok, "level populations after the pulse: " + "; ".join(out)

@check("V16-239", "photons counted in the readout window of the public T1 protocol: 60/us times the excited population integrated over the window, my own 7-level rate equations with matrix exponentials (control: very short window)")
def _():
    from equipoise import pulsed_odmr as po
    rng = _vopen_rng(17); out = []; ok = True; t = [0., 30., 300.]
    for las, win, rk in ((2., .02, {}), (50., 3., {}), (10., 3., {}), (float(rng.uniform(20, 60)), float(rng.uniform(1.5, 4)), dict(t1=.004))):
        c, M = _vopen_cycle(**rk); r = po.run_pulsed_protocol(c, po.build_t1_relaxometry_protocol(t, laser_rate_per_us=las, readout_duration_us=win), b_ext_T=(0, 0, .002)); L = _vopen_laser(M, las); A = np.zeros((8, 8)); A[:7, :7] = L; A[7, 3:6] = 60.
        n = _vopen_steady(L); S = []; R = []
        for x in t:
            v = np.r_[_vopen_expm(M, x)@_vopen_expm(L, 3.)@n, 0]; v = _vopen_expm(A, win)@v; S.append(v[7]); v[7] = 0; v[:7] = _vopen_expm(L, 3.)@v[:7]; R.append((_vopen_expm(A, win)@v)[7])
        S, R = np.array(S), np.array(R); e = float(1-S[2]/R[2]); p = float(r["contrast"][2]); f = np.abs(r["signal_photons"]/S-1).max(); ok &= abs(p-e) < max(.02*abs(e), .002) and f < .01; out.append(f"laser {las:.1f}/us, window {win:.2f} us: contrast after 300 us {p:.4f} (exact {e:.4f}), photons off by {100*f:.1f} %")
    return ok, "; ".join(out)

@check("V16-240", "ODMR contrast without a given coil direction: a field of 2 nT to 1 uT shifts the lines by less than 30 kHz (width some MHz), so the peak contrast must equal the one without a field, whatever the field direction; 0.3 mT in the plane shifts them by 0.05 MHz at most and may change it by less than 25 %")
def _():
    import equipoise as eq
    rng = _vopen_rng(15); u = rng.normal(size=3); u[2] = 0; u /= np.linalg.norm(u); out = []; ok = True
    for nm, m in (("NV", eq.OpticalCycleModel.nv_minus_preset(host_nitrogen=None)), ("own cycle", _vopen_cycle()[0])):
        f = lambda B: float(np.max(m.cw_spectrum([2840., 2870.], b_ext_T=B, laser_rate_per_us=1., mw_rabi_MHz=1.)["contrast"])); c0 = f((0, 0, 0))
        for lab, B in (("2 nT along z", (0, 0, 2e-9)), ("2 nT along x", (2e-9, 0, 0)), ("1 uT along y", (0, 1e-6, 0)), ("20 nT in the plane", tuple(2e-8*u)), ("0.3 mT in the plane", tuple(3e-4*u))): x = f(B)/c0; ok &= abs(x-1) < (.25 if "mT" in lab else .03); out.append(f"{nm}, {lab}: {x:.3f}")
    return ok, "contrast / contrast without field: " + "; ".join(out)

@check("V16-241", "15N polarisation of an NV-type cycle under light near 51 mT (excited-state level anticrossing): above 90 %, measured by Jacques et al., Phys. Rev. Lett. 102, 057403 (2009), 98 %; adiabatic elimination that drops the excited-state hyperfine coupling must say so (refusal, warning or an entry in approximations_used ok; without a nucleus there is nothing to say)")
def _():
    import dataclasses, equipoise as eq
    rng = _vopen_rng(22); out = []; ok = True; C = eq.OpticalCycleModel; Bz = float(rng.uniform(.049, .052))
    for nm, B, hx, el in (("full solver", .0507, 65., False), ("eliminated", .0507, 65., True), ("eliminated", Bz, 58., True), ("eliminated, no nucleus", .0507, 0., True)):
        c0 = C.nv_minus_preset(host_nitrogen="15N" if hx else None); c = c0 if not hx else C(manifolds=[dataclasses.replace(m, hyperfine_MHz=[(-hx, -hx, 3-hx)]) if m.role == "excited" else m for m in c0.manifolds], transitions=c0.transitions_cfg, nuclei=c0.nuclei, relaxation=c0.relaxation_cfg, temperature_K=300.)
        r, why, w = _vopen_try(lambda: c.solve_cw_steady_state(b_ext_T=(0, 0, B), laser_rate_per_us=1., adiabatic_elimination=el)); s, _y, w2 = _vopen_try(lambda: c.cw_spectrum([1450.], b_ext_T=(0, 0, B), laser_rate_per_us=1., mw_rabi_MHz=.1, adiabatic_elimination=el))
        told = r is None or any("hyperfine" in str(x).lower() for x in w+w2+[(s or {}).get("approximations_used"), (r or {}).get("warnings"), (r or {}).get("approximations_used")])
        if not hx: ok &= r is not None and not told; out.append(nm+(": a word about hyperfine" if told else ": nothing about hyperfine")); continue
        g = None if r is None else np.real(np.diag(np.asarray(r["rho"])))[:6]; p = np.nan if r is None else abs(g[::2].sum()-g[1::2].sum())/g.sum()
        ok &= p > .9 or (el and told); out.append(f"{nm}, {B*1e3:.1f} mT: "+(why if r is None else f"{p:.3f}"+(" (told)" if told else "")))
    return ok, "15N polarisation: " + "; ".join(out)

@check("V16-242", "shelving transition given by sublevel rates together with law/Ea_K, reverse or rate_multiplier: brightness of my own 7-level rate equations with the rates changed accordingly (refusal ok; control: without these options)")
def _():
    rng = _vopen_rng(18); out = []; ok = True; up = np.array([8., 70., 50.]); f = float(rng.uniform(2, 6)); ch = lambda k: {"rates_by_ms": None, "channel_rates": {(m, 0): r for m, r in zip((0, 1, -1), up)}, **k}
    for nm, o, T, u, back in (("no option", {}, 300., up, 0*up), ("Arrhenius law, 500 K barrier at 200 K", dict(law="arrhenius", Ea_K=500.), 200., up*math.exp(-2.5), 0*up), ("the same with channel_rates", ch(dict(law="arrhenius", Ea_K=500.)), 200., up*math.exp(-2.5), 0*up), (f"rate_multiplier {f:.1f}", dict(rate_multiplier=f), 300., up*f, 0*up), ("reverse at zero energy difference", dict(reverse=True, delta_K=0.), 300., up, up)):
        def run():
            c, _m = _vopen_cycle(isc=o); return c.solve_cw_steady_state(laser_rate_per_us=2., b_ext_T=(0, 0, .002), temperature_K=T)
        r, why, w = _vopen_try(run); M = _vopen_laser(_vopen_cycle(up=u)[1], 2.)
        for k in range(3): M[3+k, 6] += back[k]; M[6, 6] -= back[k]
        e = 60*_vopen_steady(M)[3:6].sum(); x = None if r is None else r["pl_rate_per_us"]; ok &= (x is not None and abs(x/e-1) < 3e-3) or (nm != "no option" and x is None); out.append(f"{nm}: "+(why if x is None else f"{x:.4f} (exact {e:.4f})"))
    return ok, "photons per us: " + "; ".join(out)

@check("V16-243", "systems whose steady state is not unique (two blocks without connection; no light and no spin relaxation; optical cycle that conserves the spin level): the answer depends on the start, so a warning or refusal is needed; controls: two unique steady states (with light; in the dark with 1/T1 = 0.001 per us), own rate equations, no such warning")
def _():
    from equipoise import open_system as osy
    out = []; ok = True; C = osy.OpticalCycleModel; strip = lambda t: "".join(c for c in str(t) if c.isalpha())
    c, M = _vopen_cycle(); r, why, w = _vopen_try(lambda: c.solve_cw_steady_state(laser_rate_per_us=2., b_ext_T=(0, 0, .002))); base = {strip(x) for x in w+list(r.get("warnings", []) or [])}; e = 60*_vopen_steady(_vopen_laser(M, 2.))[3:6].sum(); ok &= abs(r["pl_rate_per_us"]/e-1) < 3e-3; out.append(f"unique: {r['pl_rate_per_us']:.4f} photons/us (exact {e:.4f})")
    b0 = _vopen_try(lambda: osy.RateEquationEngine(_vopen_BASE()).solve_steady_state([60.])); base |= {strip(x) for x in b0[2]+list(b0[0]["warnings"] or [])}
    r, why, w = _vopen_try(lambda: _vopen_cycle(t1=1e-3)[0].solve_cw_steady_state(laser_rate_per_us=0., b_ext_T=(0, 0, .002))); new = {strip(x) for x in w+list((r or {}).get("warnings", []) or [])}-base; p = None if r is None else np.asarray(r["ground_ms_populations"]); ok &= p is not None and np.abs(p-1/3).max() < 1e-3 and not new; out.append(f"dark, 1/T1 = 0.001/us: {why if p is None else p.round(3)} (exact 1/3)"+(" with a warning" if new else ""))
    blk = {"unit": "K", "pump": {}, "levels": {"A": {"E": 0.}, "B": {"E": -70.}, "X": {"E": -10.}, "Y": {"E": -90.}}, "observables": {"B/A": "P(B)/P(A)", "X/A": "P(X)/P(A)"}, "transfers": [{"from": "A", "to": "B", "law": "one_phonon", "f0": 1e4, "reverse": True}, {"from": "X", "to": "Y", "law": "one_phonon", "f0": 1e3, "reverse": True}]}
    man = [{"name": "g", "spin": 1, "zfs_D_MHz": 2870., "role": "ground"}, {"name": "e", "spin": 1, "zfs_D_MHz": 1420., "role": "excited"}]; tr = [{"from": "g", "to": "e", "kind": "optical_pump"}, {"from": "e", "to": "g", "kind": "radiative", "rate_per_us": 60.}]
    for nm, f in (("two separate blocks", lambda: osy.RateEquationEngine(blk).solve_steady_state([60.])), ("no light, 1/T1 = 0", lambda: _vopen_cycle(t1=0.)[0].solve_cw_steady_state(laser_rate_per_us=0., b_ext_T=(0, 0, .002))), ("spin-conserving cycle, 1/T1 = 0", lambda: C(manifolds=man, transitions=tr, relaxation={"t1_rate_per_us": 0., "dephasing_rate_per_us": 1.}).solve_cw_steady_state(laser_rate_per_us=2., b_ext_T=(0, 0, .002)))):
        r, why, w = _vopen_try(f); told = r is None or bool({strip(x) for x in w+list(r.get("warnings", []) or [])}-base); ok &= told; v = "" if r is None else (np.round(r["ground_ms_populations"], 3) if "ground_ms_populations" in r else {k: round(float(x[0]), 3) for k, x in r["observables"].items()}); out.append(f"{nm}: "+("refused" if r is None else f"{v}"+(" with a warning" if told else " without a word")))
    return ok, "; ".join(out)

@check("V16-244", "spin built with a requested T2: each coherence between neighbouring levels, followed in time through the public pulse runner, must decay with that T2 (own logarithmic slope); above spin 1 one of them is enough, and a refusal or warning is ok")
def _():
    from equipoise import pulsed_odmr as po
    rng = _vopen_rng(16); out = []; ok = True; known = set(); t = np.array([1., 11.])
    for s, T1, T2 in ((.5, 50., 20.), (1., 50., 20.), (1.5, 50., 20.), (2., 40., 60.), (float(rng.choice([1.5, 2., 2.5])), float(rng.uniform(30, 80)), float(rng.uniform(15, 30)))):
        r, why, w = _vopen_try(lambda: po.build_isolated_spin_cycle(spin=s, larmor_MHz=300., t1_us=T1, t2_us=T2, temperature_K=1e6), known); d = int(2*s+1)
        if r is None or w: ok &= s > 1; out.append(f"S = {s}: "+(why or "warned")); continue
        x = []
        for k in range(d-1):
            rho = np.eye(d, dtype=complex)/d; rho[k, k+1] = rho[k+1, k] = .5/d
            y = [abs(q[k, k+1]) for q in po.run_pulsed_protocol(r[0], {"protocol": "x", "defaults": {"mw_freq_MHz": 0., "mw_rabi_MHz": 0., "laser_rate_per_us": 0.}, "sweep": {"parameter": "tau", "values": t, "unit": "us"}, "sequence": [{"kind": "wait", "duration_us": "tau"}]}, b_ext_T=r[1], initial_rho=rho)["final_rhos"]]; x.append(10/math.log(y[0]/y[1]))
        ok &= bool((np.max if s <= 1 else np.min)(np.abs(np.array(x)/T2-1)) < .05); out.append(f"S = {s}, asked T1 {T1:.0f}, T2 {T2:.1f}: T2 = {np.round(x, 1)}")
    return ok, "us; " + "; ".join(out)

@check("V16-245", "relaxometry bridge with a host nucleus in the optical cycle: the three ground populations add to 1 and follow my own 7-level rate equations (3 us of laser, then dark), which the nucleus does not change; the same with the sample, whose rate is added to 1/T1")
def _():
    import equipoise as eq
    rng = _vopen_rng(1); dyn, s0 = _vopen_free("triangular_2d"); out = []; ok = True; A = lambda p, z: np.diag([p, p, z])
    for nm, nu, las, t1, W in (("no nucleus", (), 3., .01, [5., 60.]), ("15N", (dict(spin=.5, hyperfine_MHz=A(3.65, 3.03), gamma_MHz_per_T=-4.316),), 3., .01, [5., 60.]),
                               ("nucleus drawn at random", (dict(spin=.5, hyperfine_MHz=A(rng.uniform(1, 5), rng.uniform(1, 5)), gamma_MHz_per_T=10.7),), rng.uniform(2, 5), rng.uniform(.004, .02), [4., 90.])):
        c = _vopen_cycle(nu, t1=t1)[0]
        def own(rate): M = _vopen_cycle(t1=rate)[1]; v = _vopen_expm(_vopen_laser(M, las), 3.)@(np.array([1., 1, 1, 0, 0, 0, 0])/3); return np.array([(lambda x: x[[1, 0, 2]]/x[:3].sum())(_vopen_expm(M, w)@v) for w in W])
        r = eq.evaluate_defect_relaxometry_and_nmr_bridge(dyn, standoff_distance_angstrom=9., lattice_constant_angstrom=4., optical_cycle=c, wait_times_us=W, b_ext_T=(0, 0, .003), cw_freqs_MHz=[2786.], laser_rate_per_us=las)["t1_relaxometry_curve"]
        P = np.asarray(r["ground_populations_baseline"]); Q = np.asarray(r["ground_populations_with_sample"]); ex = own(t1); eq2 = own(float(r["total_t1_rate_per_us"])); ok &= all(bool(np.all(np.abs(p-e) < .07) and np.all(np.abs(p.sum(1)-1) < .01)) for p, e in ((P, ex), (Q, eq2)))
        out.append(f"{nm}, after {W[0]:g} us: m = +1, 0, -1 " + ", ".join(f"{x:.2f}" for x in P[0]) + " (exact " + ", ".join(f"{x:.2f}" for x in ex[0]) + f"), sum after {W[-1]:g} us {P[-1].sum():.2f}, with the sample ({r['total_t1_rate_per_us']:.3f}/us) {Q[-1].sum():.2f}")
    return ok, "; ".join(out)

@check("V16-246", "uncorrelated spins, relaxometry bridge without site_area_angstrom2: closed d^-4 law of the dipole field with the true area per site; honeycomb and kagome models with their default q points, "
       "a triangular model and a square lattice given by its site positions with a fine q mesh around q = 0, and triangular q points folded into the hexagonal zone (refusal ok, not for the plain triangular mesh)")
def _():
    rng = _vopen_rng(2); h = 3**.5/2; out = []; ok = True; b = 2*math.pi*np.linalg.inv(np.array([[1, 0], [.5, h]])).T
    def fold(n):
        q = []
        for i in range(n):
            for j in range(n): q.append(min(((i/n+m)*b[0]+(j/n+k)*b[1] for m in (-1, 0, 1) for k in (-1, 0, 1)), key=lambda v: (round(v@v, 9), round(v[0], 9), round(v[1], 9))))
        return np.array(q)
    def win(f, n=28): x = ((np.arange(n)+.5)/n*2-1)*math.pi*f; return np.array([(i, j) for i in x for j in x])
    f = rng.uniform(.15, .35)
    for nm, fam, kw, q, ar, a, d in (("triangular", "triangular_2d", {}, None, h, 4., 2.), ("honeycomb", "kitaev_honeycomb", dict(l2=2), None, 1.5*h, 3.2, 2.), ("honeycomb, other scale", "kitaev_honeycomb", dict(l2=2), None, 1.5*h, *(lambda a: (a, a*rng.uniform(.5, .8)))(rng.uniform(2.5, 6.))),
                                     ("kagome", "kagome_2d", {}, None, h/3, 5.4, 2.7), (f"window of {f:.2f} of the zone width", "triangular_2d", {}, win(f), h, 4., 16./f), ("window of 0.40, square lattice given by its sites", None, {}, win(.4), 1., 4., 40.), ("folded zone", "triangular_2d", {}, fold(9), h, 4., 2.)):
        dyn, s0 = _vopen_free(fam, q, **kw) if fam else _vopen_stack(1, q); r, why, w = _vopen_bridge(dyn, d, a); ex = _vopen_sheet(d, (1, 1, 1), ar*a*a, s0)
        ok &= (r is None and nm != "triangular") or (r is not None and abs(r/ex-1) < .06); out.append(f"{nm} (d = {d:.1f} A): " + (why if r is None else f"{r/ex:.3f}"))
    return ok, "rate / exact: " + "; ".join(out)

@check("V16-247", "uncorrelated spins, q points that differ only in q_z: a stack of two layers, the nearer one at height d, gives between 1 and 2 times the closed d^-4 law of one layer; "
       "nv_stray_field_t1_rate and stray_field_singlet_triplet_gradient_rate with a given site area give exactly 1, closed d^-4 and d^-6 laws (refusal ok, not for one value of q_z)")
def _():
    import equipoise as eq
    rng = _vopen_rng(3); out = []; ok = True
    sq = lambda n, *z: np.array([(2*math.pi*i/n, 2*math.pi*j/n)+((zz,) if z else ()) for i in range(n) for j in range(n) for zz in (z or (0,))])
    for nm, nz, q, a, d in (("one layer", 1, sq(8), 4., 3.), ("two layers, default q points", 2, None, 4., 2.), ("two layers, 3 values of q_z", 2, sq(8, 0., 2., 4.), 4., 3.), ("two layers, 4 values of q_z", 2, sq(8, 0., 1.5, 3., 4.5), rng.uniform(3, 6), 2.5)):
        dyn, s0 = _vopen_stack(nz, q); r, why, w = _vopen_bridge(dyn, d, a, **({} if nz > 1 else dict(site_area_angstrom2=a*a))); x = None if r is None else r/_vopen_sheet(d, (1, 1, 1), a*a, s0)
        ok &= (x is None and nz > 1) or (x is not None and .95 < x < nz*1.05); out.append(f"bridge, {nm}: " + (why if x is None else f"{x:.2f}"))
    for nz in (1, int(rng.integers(2, 7))):
        d = rng.uniform(15, 60); a = 4.; x = ((np.arange(24)+.5)/24*2-1)*8/d; q = np.array([(i, j, .3*k) for i in x for j in x for k in range(nz)])
        S = np.broadcast_to(np.eye(3), (len(q), 3, 3))
        for nm, f in (("nv_stray_field_t1_rate", lambda: eq.nv_stray_field_t1_rate(q, S, d, nv_axis=(1, 1, 1), site_area_angstrom2=a*a)["rate_per_s"]/_vopen_sheet(d, (1, 1, 1), a*a)), ("singlet-triplet rate", lambda: eq.stray_field_singlet_triplet_gradient_rate(q, S, d, (0, 0, .43), site_area_angstrom2=a*a)["rate_per_s"]/_vopen_gradient(d, a*a, .43))):
            r, why, w = _vopen_try(f); ok &= (r is None and nz > 1) or (r is not None and abs(r-1) < .06); out.append(f"{nm}, {nz} value(s) of q_z: " + (why if r is None else f"{r:.2f}"))
    return ok, "rate / one layer: " + "; ".join(out)

@check("V16-248", "uncorrelated spins, nv_stray_field_t1_rate and stray_field_singlet_triplet_gradient_rate without dq_area_inv_angstrom2: closed d^-4 and d^-6 laws of the dipole field, for q points on a logarithmic and on a polar mesh (refusal or warning ok, not for the two uniform meshes: square, and triangular cut to a disk)")
def _():
    import equipoise as eq
    rng = _vopen_rng(4); out = []; ok = True; known = set(); ten = lambda x: np.array([(i, j) for i in x for j in x])
    def pol(n, m, Q): r = (np.arange(n)+.5)*Q/n; p = np.arange(m)*2*math.pi/m; return np.c_[np.outer(r, np.cos(p)).ravel(), np.outer(r, np.sin(p)).ravel()]
    def lg(n, dec, Q): g = np.geomspace(Q/dec, Q, n); return ten(np.r_[-g[::-1], g])
    hx = np.array([(i+j/2, j*3**.5/2) for i in range(-40, 41) for j in range(-40, 41)])*8/90/22; hx = hx[np.linalg.norm(hx, axis=1) < 8/90]; ee = lambda q: np.broadcast_to(np.eye(3), (len(q), 3, 3))
    n, m = int(rng.integers(18, 30)), int(rng.integers(20, 40)); d2 = rng.uniform(30, 300)
    for nm, q, d in (("uniform", ten(np.linspace(-8/90, 8/90, 33)), 90.), ("uniform, triangular in a disk", hx, 90.), ("logarithmic 32 x 32", lg(16, 100, 8/90), 90.), ("polar 24 x 32", pol(24, 32, 8/90), 90.), (f"logarithmic {2*n} x {2*n}, d = {d2:.0f} A", lg(n, 50, 8/d2), d2), (f"polar {n} x {m}", pol(n, m, 8/d2), d2)):
        r, why, w = _vopen_try(lambda: eq.nv_stray_field_t1_rate(q, ee(q), d, nv_axis=(0, 0, 1), site_area_angstrom2=16.)["rate_per_s"]/_vopen_sheet(d, (0, 0, 1), 16.), known)
        u = "uniform" in nm; good = r is not None and abs(r-1) < (.05 if u else .35); ok &= (good and not (u and w)) or (not u and (r is None or len(w) > 0)); out.append(f"{nm}: " + (why if r is None else f"{r:.4f}") + (" with a warning" if w else ""))
    k2 = set()
    for nm, q, d in (("uniform", hx*1.6, 90.), (f"polar {n} x {m}", pol(n, m, 13/d2), d2)):
        r, why, w = _vopen_try(lambda: eq.stray_field_singlet_triplet_gradient_rate(q, ee(q), d, (0, 0, .43), site_area_angstrom2=16.)["rate_per_s"]/_vopen_gradient(d, 16., .43), k2)
        ok &= (r is not None and abs(r-1) < (.05 if nm == "uniform" else .35)) or (nm != "uniform" and (r is None or len(w) > 0)); out.append(f"singlet-triplet, {nm}: " + (why if r is None else f"{r:.4f}") + (" with a warning" if w else ""))
    return ok, "rate / exact: " + "; ".join(out)

@check("V16-249", "ferromagnetic layer, relaxation rate at 5 to 160 nm: my own integral over q of the dipole field with the magnon energies h + 2 J sum(1 - cos q.a), Bose factors and the stated Gaussian width (warning ok above 50 nm)")
def _():
    import equipoise as eq
    from equipoise import lswt
    rng = _vopen_rng(6); I = np.eye(3); KB = .08617333262; G = 2.0028*_vopen_MUB/_vopen_HB; h3 = 3**.5/2; out = []; ok = True; base = None; strip = lambda t: "".join(c for c in t if c.isalpha())
    lat = {"triangular": ([(1, 0), (.5, h3), (-.5, h3)], [(1, 0), (.5, h3)], h3), "square": ([(1, 0), (0, 1)], [(1, 0), (0, 1)], 1.)}
    def own(bonds, area, J, h, a, d, T, om, sg):   # moments along x, sensor axis (1, 0, 1); Gauss-Laguerre in q, midpoint rule in the angle
        x, w = np.polynomial.laguerre.laggauss(60); P = (np.arange(72)+.5)*2*math.pi/72; Q, F = np.meshgrid(x/(2*d), P, indexing="ij")
        E = h+2*J*sum(1-np.cos(Q*a*(np.cos(F)*b[0]+np.sin(F)*b[1])) for b in bonds); g = lambda y: np.exp(-.5*(y/sg)**2)/(sg*math.sqrt(2*math.pi)); n = 1/np.expm1(E/KB/T)
        S = .5*((1+n)*g(om-E)+n*g(om+E))*4*_vopen_MUB**2*_vopen_HB/_vopen_MEV*2*math.pi
        f = (Q*1e10)**2*(1+np.sin(F)**2)*(2-(1+np.cos(F)**2)/2)*S*Q*1e20
        return .5*G**2*(_vopen_MU0/2)**2*float((w@f).sum())*2*math.pi/72/(2*d)/(4*math.pi**2)/(a*a*area*1e-20)
    for nm, a, d, J, h, T in (("triangular", 3.8, 50., 1.2, .3, 25.), ("triangular", 3., 1000., 1.2, .3, 25.), ("square", 3.2, 1600., 2., .2, 40.), (("triangular", "square")[int(rng.integers(2))], rng.uniform(2.8, 4.2), rng.uniform(1100, 1600), rng.uniform(1, 3), .25, 30.)):
        bn, vec, ar = lat[nm]; m = lswt.LinearSpinWaveModel(1, [(0, 0, np.array([*b, 0.]), -J*I) for b in bn], spin_lengths=[1.], sublattice_positions=np.zeros((1, 3)), g_tensors=np.array([2*I]), eff_field_meV=[h, 0, 0], lattice_vectors=np.array([[*v, 0.] for v in vec]))
        r, why, w = _vopen_try(lambda: eq.evaluate_lswt_stray_field_t1_rate(m, np.array([[1., 0, 0]]), d, probe_omega_meV=.0119, lattice_scale_angstrom=a, temperature_K=T, nv_axis=(1, 0, 1)))
        x = None if r is None else r["rate_per_s"]/own(bn, ar, J, h, a, d, T, .0119, .5); txt = {strip(t) for t in w+list((r or {}).get("warnings", []))}; base = txt if base is None else base; told = bool(txt-base)
        ok &= (x is not None and abs(x-1) < .05) or (d > 500 and (x is None or told)); out.append(f"{nm}, a = {a:.1f} A, d = {d/10:.0f} nm: " + (why if x is None else f"{x:.3f}") + (" with a warning about it" if told else ""))
    return ok, "rate / exact: " + "; ".join(out)

@check("V16-250", "uncorrelated spins on elongated triangular clusters, relaxometry bridge: closed d^-4 law of the dipole field, or a warning that the q mesh is too coarse (refusal or warning ok, not for the 24 x 24 cluster)")
def _():
    rng = _vopen_rng(5); h = 3**.5/2; out = []; ok = True; known = set(); b = 2*math.pi*np.linalg.inv(np.array([[1, 0], [.5, h]])).T
    for L1, L2, d in ((24, 24, 12.), (256, 2, 16.), (200, 4, 20.), (int(rng.integers(120, 240)), 2, 11.)):
        dyn, s0 = _vopen_free("triangular_2d", np.array([i/L1*b[0]+j/L2*b[1] for i in range(L1) for j in range(L2)])); r, why, w = _vopen_bridge(dyn, d, 4., known, site_area_angstrom2=16*h)
        x = None if r is None else r/_vopen_sheet(d, (1, 1, 1), 16*h, s0); ok &= (x is not None and abs(x-1) < .06) or (L1 != L2 and (x is None or len(w) > 0)); out.append(f"{L1} x {L2}, d = {d:.0f} A: " + (why if x is None else f"{x:.3f}") + (" with a warning" if w else ""))
    return ok, "rate / exact: " + "; ".join(out)

@check("V16-251", "rate engine: N/R = 900 n_P/(250 n_S) of my own two-level balance; the offset E of a level with sublevels must count, a nonlinear loss must not be dropped, and misspelt keys or level names must be refused (refusal or warning ok; control: plain input)")
def _():
    from equipoise import open_system as osy
    rng = _vopen_rng(20); T = float(rng.uniform(40, 90)); out = []; ok = True; known = set(); k2 = set(); R = osy.RateEquationEngine; ratio = lambda M: 900/250*(lambda n: n[1]/n[0])(np.linalg.solve(M, [-1., 0])); lev = _vopen_BASE()["levels"]
    def nl(k):   # my own Newton iteration with an extra loss k n_P^2
        n = np.array([1e-4, 1e-3]); M = _vopen_two(T)
        for _ in range(60): n = n-np.linalg.solve(M-np.diag([0, 2*k*n[1]]), M@n+np.array([1., 0])-np.array([0, k*n[1]**2]))
        return 900/250*n[1]/n[0]
    for nm, sp, e in (("plain", _vopen_BASE(), ratio(_vopen_two(T))), ("E = 40 with one sublevel at 0", _vopen_BASE(levels={**lev, "S": {"E": 40., "manifold": {"a": 0.}, "A_rad": 250., "emits": "R"}}), ratio(_vopen_two(T, 110.))), ("E = -30 with one sublevel at 0", _vopen_BASE(levels={**lev, "S": {"E": -30., "manifold": {"a": 0.}, "A_rad": 250., "emits": "R"}}), ratio(_vopen_two(T, 40.))), ("loss 1e6 n_P^2", _vopen_BASE(nonlinear_terms=[{"species_a": "P", "rate": 1e6}]), nl(1e6)),
            ("level key Arad", _vopen_BASE(levels={**lev, "P": {"E": -70., "Arad": 900., "emits": "N"}}), None), ("level key degenracy", _vopen_BASE(levels={**lev, "P": {**lev["P"], "degenracy": 4}}), None), ("top-level key transfer", {**_vopen_BASE(), "transfer": [{"from": "S", "to": "P", "rate": 1.}]}, None), ("top-level key pmup", {**_vopen_BASE(), "pmup": {"P": 1.}}, None)):
        r, why, w = _vopen_try(lambda: R(sp).solve_steady_state([T]), known); told = r is None or bool(w); x = np.nan if r is None else float(r["observables"]["N/R"][0]); ok &= (e is not None and abs(x/e-1) < 1e-3) or (told and nm != "plain"); out.append(f"{nm}: "+("refused" if r is None else f"{x:.3f}"+(" (warned)" if told else ""))+("" if e is None else f" (exact {e:.3f})"))
    for nm in ("S", "s"):
        r, why, w = _vopen_try(lambda: R(_vopen_BASE()).solve_pulse_response(T, [2e-3], initial_populations={nm: 1.}), k2); x = None if r is None else r["populations"][0]; e = _vopen_expm(_vopen_two(T), 2e-3)@[1., 0]; ok &= (x is not None and np.abs(x-e).max() < 1e-6) if nm == "S" else (x is None or bool(w)); out.append(f"start in level {nm!r}, populations after 2 ms: "+("refused" if x is None else f"{x.round(4)} (exact {e.round(4)})"))
    return ok, f"N/R at {T:.0f} K: " + "; ".join(out)

@check("V16-252", "averages of x and x^2 over a distribution with mean 2 and standard deviation 0.7: 2 and 4.49; width keys that a distribution does not know and unknown parameter names must be refused (refusal or warning ok; control: gaussian with sigma)")
def _():
    from equipoise import open_system as osy
    rng = _vopen_rng(19); s = float(rng.uniform(.3, .9)); out = []; ok = True; known = set()
    for nm, d, sd, strict in (("x", {"kind": "gaussian", "sigma": .7}, .7, 1), ("x", {"kind": "lognormal", "mean": 2., "std": .7}, .7, 0), ("x", {"kind": "uniform", "mean": 2., "sigma": .7}, .7, 0), ("x", {"kind": "uniform", "mean": 2., "std": round(s, 3)}, round(s, 3), 0), ("x", {"kind": "gaussian", "sigma_log": .7}, None, 0), ("z", {"kind": "gaussian", "sigma": .7}, None, 0)):
        r, why, w = _vopen_try(lambda: osy.average_callable_over_distributions(lambda p: {"a": p["x"], "b": p["x"]**2}, {"x": 2.}, {nm: d}, n_samples=20000, seed=5), known)
        if r is None or w: ok &= not strict; out.append(f"{nm}: {d}: refused or warned"); continue
        a, b = float(r["means"]["a"]), float(r["means"]["b"]); e = float(np.max(r["jackknife_se"]["b"])); good = sd is not None and abs(a-2) < .03 and abs(b-4-sd**2) < .02+5*min(e, .05); ok &= good; out.append(f"{nm}: {d}: {a:.3f}, {b:.3f} +- {e:.3f}"+("" if sd is None else f" (exact 2, {4+sd**2:.3f})"))
    return ok, "; ".join(out)

@check("V16-253", "decay with pair loss k n_P^2 on a 1 ms time grid for faster and faster transfer: my own implicit integration on a fine graded grid (Richardson), 1 % (warning ok for the fast cases)")
def _():
    from equipoise import open_system as osy
    rng = _vopen_rng(21); out = []; ok = True; known = set(); t1 = 2e-3
    def own(M, k):
        def be(m):
            n = np.array([1., 0.])
            for h in np.diff(t1*np.linspace(0, 1, m+1)**4):
                x = n.copy()
                for _ in range(4): x = x-np.linalg.solve(np.eye(2)-h*(M-np.diag([0, 2*k*x[1]])), x-n-h*(M@x-np.array([0, k*x[1]**2])))
                n = x
            return n
        a, b, c = be(400), be(800), be(1600); return (8*c-6*b+a)/3
    for T, f0, k in ((8., 1e5, 1e3), (8., 3e7, 1e3), (12., 1e8, 3e2), (float(rng.uniform(6, 15)), float(10**rng.uniform(7.6, 8.5)), 1e3)):
        r, why, w = _vopen_try(lambda: osy.RateEquationEngine(_vopen_BASE(transfers=[{"from": "S", "to": "P", "law": "one_phonon", "f0": f0, "reverse": True}], nonlinear_terms=[{"species_a": "P", "rate": k}])).solve_nonlinear_transient(T, [1e-3, 2e-3], initial_populations=[1, 0]), known)
        e = own(_vopen_two(T, f0=f0), k)[1]; told = r is None or bool(w); x = np.nan if r is None else r["populations"][-1][1]; ok &= abs(x/e-1) < .01 or (told and f0 > 1e6); out.append(f"transfer {f0:.1e}/s at {T:.0f} K: "+(why or f"{x:.4f}")+(" (warned)" if told else "")+f" (exact {e:.4f})")
    return ok, "n_P after 2 ms: " + "; ".join(out)

@check("V16-254", "rare-earth ion in a magnetic field that is part of the specification: specific heat from my own diagonalisation of B20 (3 Jz^2 - J(J+1)) + gJ muB B.J, also after to_dict and back and when a tiny extra field is passed; moment along z at a tiny extra field; two different fields in one specification must be refused (refusal or warning ok when an extra field is passed)")
def _():
    from equipoise import single_ion as si
    rng = _vopen_rng(26); out = []; ok = True; known = set(); kB = .08617333262; mu = .05788381806
    for ion, J, g, B20, B, T in (("Ce3+", 2.5, 6/7, 1.1, (2., 1., 4.), 2.), ("Yb3+", 3.5, 8/7, -.6, tuple(rng.uniform(1, 6, 3)), 3.)):
        X = _vopen_ops(J); H = B20*(3*X[2]@X[2]-J*(J+1)*np.eye(len(X[0])))
        def C(b):
            e = np.linalg.eigvalsh(H+g*mu*sum(b[a]*X[a] for a in range(3))); p = np.exp(-(e-e[0])/kB/T); p /= p.sum(); return 8.314462618*(p@e**2-(p@e)**2)/(kB*T)**2
        ev, V = np.linalg.eigh(H+g*mu*sum(B[a]*X[a] for a in range(3))); q = np.exp(-(ev-ev[0])/kB/T); mz = -g*float((q/q.sum())@np.real(np.einsum("in,ij,jn->n", V.conj(), X[2], V)))
        s = si.solve_single_ion({"shell": ion, "energy_unit": "meV", "crystal_field": {"B20": B20}, "b_field_T": B}); c = lambda r, **k: float(r.thermodynamics_vs_T([T], **k)["specific_heat_J_per_mol_K"][0]); e = C(B)
        for nm, f in (("directly", lambda: c(s)), ("after to_dict", lambda: c(si.solve_single_ion(s.spec.to_dict()))), ("with 1 nT extra", lambda: c(s, b_field_T=(0, 0, 1e-9))), ("moment, 1 nT extra", lambda: float(s.magnetization_vs_field([1e-9], T, direction=(0, 0, 1))["moment_parallel_muB"][0]))):
            r, why, w = _vopen_try(f, known); told = r is None or bool(w); ok &= (r is not None and abs(r/(mz if "moment" in nm else e)-1) < 5e-3) or (told and "extra" in nm); out.append(f"{ion}, {nm}: "+(why if r is None else f"{r:.3f}"+(" (warned)" if w else "")))
        out.append(f"(exact {e:.3f}, without field {C((0, 0, 0)):.3f}; moment {mz:.3f} mu_B)")
    r, why, w = _vopen_try(lambda: si.solve_single_ion({"shell": "Ce3+", "energy_unit": "meV", "crystal_field": {"B20": 1.1}, "b_field_T": (0, 0, 4.), "b_field_c3_spherical": (3., 90., 0.)}), known); ok &= r is None or bool(w); out.append("two different fields in one specification: "+("refused" if r is None else "warned" if w else "accepted without a word"))
    return ok, "C in J/(mol K): " + "; ".join(out)

@check("V16-255", "spin-ice model with a material name and an own value of one parameter: the given value must be used (refusal or warning ok; control: values without a material name, material name without values)")
def _():
    from equipoise import spin_ice as si
    out = []; ok = True; known = set()
    for mat, kw in ((None, dict(J_global_K=-1., D_dipolar_K=.8, mu_eff_muB=5.)), ("Dy2Ti2O7", {}), ("Dy2Ti2O7", dict(J_global_K=-1.)), ("Ho2Ti2O7", dict(D_dipolar_K=0.)), ("Ho2Ti2O7", dict(J_global_K=-3.72)), ("Dy2Ti2O7", dict(mu_eff_muB=5.)), ("Ho2Ti2O7", dict(lattice_a_angstrom=10.3))):
        r, why, w = _vopen_try(lambda: si.PyrochloreSpinIceModel(1, **({"material_preset": mat} if mat else {}), **kw), known); g = None if r is None else {k: float(getattr(r, k)) for k in kw}; ok &= (g == kw and not (w and not kw)) or (bool(kw) and mat is not None and (r is None or bool(w))); out.append(f"{mat}, given {kw}: "+("refused" if r is None else f"used {g}")+(" (warned)" if w else ""))
    return ok, "; ".join(out)

# ==================== V16-256 to V16-286: downfolding, declarative fits, distribution averages, published pages

def _vfitp_rng(k):
    import numpy as np
    return np.random.default_rng([int(os.environ.get("AUDIT_SEED", "16")), k])

def _vfitp_try(f):
    """(value, warning texts, None) or (None, warning texts, reason of the refusal); only the errors that a refusal may raise are caught"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: x = f(); why = None
        except (ValueError, KeyError, NotImplementedError, TypeError) as e: x, why = None, f"{type(e).__name__}: {str(e)[:70]}"
    return x, [str(m.message) for m in w], why

def _vfitp_txt(texts):
    """warning texts without their numbers: a warning counts as a report of the problem only if the control does not give the same one"""
    return {re.sub(r"[-+.\d]+", "", str(m)) for m in texts}

def _vfitp_fit(par, data, **kw):
    from equipoise.fitting import run_declarative_fit
    top = {k: kw.pop(k) for k in ("residual", "priors") if k in kw}
    return run_declarative_fit(dict(parameters=par, datasets=data, **top), **kw)

def _vfitp_wls(A, y, s=None, dof=None):
    """closed-form least squares: values, standard errors, residual variance (columns scaled first)"""
    import numpy as np
    W = A if s is None else A/np.asarray(s)[:, None]; z = y if s is None else y/s; n = np.linalg.norm(W, axis=0); Q, R = np.linalg.qr(W/n); c = np.linalg.solve(R, Q.T@z); r = z-(W/n)@c
    v = float(r@r)/(len(y)-A.shape[1]); C = np.linalg.inv(R)@np.linalg.inv(R).T
    return c/n, np.sqrt(np.diag(C)*(v if s is None else 1.))/n, v

def _vfitp_L():
    """orbital momentum matrices in the real basis and the transformation from |m> (Condon-Shortley)"""
    import numpy as np
    r = math.sqrt(.5); U = np.zeros((5, 5), complex); U[1, 0] = U[3, 0] = 1j*r; U[1, 1] = r; U[3, 1] = -r; U[0, 2] = 1j*r; U[4, 2] = -1j*r; U[0, 3] = U[4, 3] = r; U[2, 4] = 1     # rows m = -2..2
    P = np.diag([math.sqrt(6-m*(m+1)) for m in (-2, -1, 0, 1)], -1); return np.array([U.conj().T@x@U for x in ((P+P.T)/2, (P-P.T)/2j, np.diag([-2., -1, 0, 1, 2]))]), U

def _vfitp_one(hc, soc, B=(0, 0, 0), g=2., k=1.):
    """one-electron matrix (orbital x spin): crystal field, k*soc L.S, Zeeman energy"""
    import numpy as np
    n = len(hc); L = _vfitp_L()[0][:, :n, :n]; s = _vfitp_spin(.5); return np.kron(hc, np.eye(2))+sum(k*soc*np.kron(L[c], s[c])+.0578838180*B[c]*(k*np.kron(L[c], np.eye(2))+g*np.kron(np.eye(n), s[c])) for c in range(3))

def _vfitp_coul(F0, F2, F4):
    """<ab|V|cd> of a d shell from Slater integrals, Gaunt coefficients by numerical integration over the sphere"""
    import numpy as np
    x, w = np.polynomial.legendre.leggauss(12); ph = np.arange(12)*np.pi/6; X, F = [q.ravel() for q in np.meshgrid(x, ph, indexing="ij")]; W = np.repeat(w, 12)*np.pi/6; s = np.sqrt(1-X*X); u = np.array([s*np.cos(F), s*np.sin(F), X]); a, b, c = u
    Y = math.sqrt(15/4/np.pi)*np.array([b*c, a*c, a*b, (a*a-b*b)/2, (3*c*c-1)/2/math.sqrt(3)]); R = np.einsum("an,cn,n->acn", Y, Y, W); V = np.zeros((5,)*4); Pk = lambda k: np.polynomial.legendre.legval(u.T@u, [0]*k+[1])
    for k, Fk in ((0, F0), (2, F2), (4, F4)): V += Fk*np.einsum("acn,nm,bdm->abcd", R, Pk(k), R, optimize=True)
    return V

def _vfitp_kana(U, J):
    import numpy as np
    V = np.zeros((3,)*4)
    for a in range(3):
        for b in range(3): V[a, b, a, b] += U-2*J; V[a, b, b, a] += J; V[a, a, b, b] += J
        # equal orbitals: U-2J+J+J = U
    return V

def _vfitp_many(M, N, h, V=None):
    """matrix of sum h_pq c+p c_q + 1/2 sum V_abcd c+a c+b c_d c_c for N electrons in M modes; V may be a list of (first mode, V)"""
    import numpy as np, itertools
    b = [sum(1 << i for i in c) for c in itertools.combinations(range(M), N)]; ix = {x: i for i, x in enumerate(b)}; H = np.zeros((len(b),)*2, complex); sg = lambda x, m: -1 if bin(x & ((1 << m)-1)).count("1") & 1 else 1
    one = {q: [(p, h[p, q]) for p in range(M) if abs(h[p, q]) > 1e-12] for q in range(M)}; two = {}
    for o, W in ([] if V is None else V if isinstance(V, list) else [(0, V)]):
        for a, c, d, e in zip(*np.nonzero(abs(W) > 1e-9)):
            for s in (0, 1):
                for t in (0, 1):
                    p, q, r, z = o+2*a+s, o+2*c+t, o+2*e+t, o+2*d+s
                    if p != q and r != z: two.setdefault((z, r), []).append((q, p, .5*W[a, c, d, e]))
    for i, x in enumerate(b):
        occ = [m for m in range(M) if x >> m & 1]
        for q in occ:
            y = x ^ (1 << q); f = sg(x, q)
            for p, v in one[q]:
                if not y >> p & 1: H[ix[y | 1 << p], i] += v*f*sg(y, p)
            for r in occ:
                if r == q: continue
                y2 = y ^ (1 << r); f2 = f*sg(y, r)
                for c1, c2, v in two.get((q, r), ()):
                    if y2 >> c1 & 1: continue
                    y3 = y2 | 1 << c1
                    if not y3 >> c2 & 1: H[ix[y3 | 1 << c2], i] += v*f2*sg(y2, c1)*sg(y3, c2)
    return H, b

def _vfitp_spin(I):
    """Sx, Sy, Sz for spin I, highest m first"""
    import numpy as np
    m = np.arange(I, -I-1, -1); p = np.diag([math.sqrt(I*(I+1)-q*(q+1)) for q in m[1:]], 1); return np.array([(p+p.T)/2, (p-p.T)/2j, np.diag(m)])

def _vfitp_d3(N, B, C, soc, tq, tet, teg):
    """own levels (meV) and <Sz^2> of a d^N ion in a tetragonal field: 10Dq, E(xy)-E(yz,zx) = tet, E(x2-y2)-E(z2) = teg; Racah B, C"""
    import numpy as np
    n = 5; e = np.array([-.4*tq-tet/3, -.4*tq-tet/3, -.4*tq+2*tet/3, .6*tq+teg/2, .6*tq-teg/2]); h = _vfitp_one(np.diag(e), soc); H, b = _vfitp_many(2*n, N, h, _vfitp_coul(0., 49*B+7*C, 441*C/35)); w, v = np.linalg.eigh(H)
    sz = np.array([sum(.5-(m & 1) for m in range(2*n) if x >> m & 1) for x in b]); return w-w[0], (sz**2)@abs(v)**2

def _vfitp_cf(n, tq=0., trig=0., tet=0., teg=0.):
    """crystal field in the local cubic frame: 10Dq, trigonal E(a1)-E(e) = trig along [111] and tetragonal E(xy)-E(yz,zx) = tet inside t2g, E(x2-y2)-E(z2) = teg"""
    import numpy as np
    h = np.zeros((n, n)); h[:3, :3] = trig/3*(1-np.eye(3))+np.diag([-tet/3, -tet/3, 2*tet/3])
    if n == 5: h += tq*np.diag([-.4, -.4, -.4, .6, .6])+teg/2*np.diag([0, 0, 0, 1., -1.])
    return h

def _vfitp_V(n, U, J):
    """Coulomb integrals: Kanamori for t2g; d shell with J = (F2+F4)/14, F4/F2 = 0.625, U = F0 + 4(F2+F4)/49"""
    return _vfitp_kana(U, J) if n == 3 else _vfitp_coul(U-4/49*14*J, 14*J/1.625, 14*J*.625/1.625)

def _vfitp_su2(R1, R2):
    """spin rotation from the frame of site 2 to the frame of site 1 (columns of R = local axes)"""
    import numpy as np
    R1, R2 = [np.asarray(R)*np.sign(np.linalg.det(R)) for R in (R1, R2)]; R = R1.T@R2; t = math.acos(min(1., max(-1., (np.trace(R)-1)/2)))
    if t < 1e-9: return np.eye(2, dtype=complex)
    if math.pi-t < 1e-5: w, v = np.linalg.eigh((R+R.T)/2); a = v[:, -1]
    else: a = np.array([R[2, 1]-R[1, 2], R[0, 2]-R[2, 0], R[1, 0]-R[0, 1]])/(2*math.sin(t))
    s = 2*np.einsum("a,aij->ij", a, _vfitp_spin(.5)); return math.cos(t/2)*np.eye(2)-1j*math.sin(t/2)*s

def _vfitp_pair(N, h1, h2, T, V, G=None):
    """exact levels of two N-electron ions, H_hop = -(c1+ T c2 + h.c.) with T in spin-orbital space; with G = (states of ion 1, states of ion 2) the levels with the largest weight on these products"""
    import numpy as np
    M = len(h1); h = np.zeros((2*M,)*2, complex); h[:M, :M] = h1; h[M:, M:] = h2; h[:M, M:] = -T; h[M:, :M] = -T.conj().T; H, b = _vfitp_many(2*M, 2*N, h, [(0, V), (M, V)]); E, v = np.linalg.eigh(H)
    if G is None: return E
    P = 0
    for A, B in G:
        s = []
        for q, sel in ((h1, A), (h2, B)): K, c = _vfitp_many(M, N, q, V); w = np.linalg.eigh(K)[1][:, sel]; s.append({x: w[i] for i, x in enumerate(c)})
        z = np.zeros(len(s[0][min(s[0])])*len(s[1][min(s[1])])); X = np.array([np.kron(s[0][x & (1 << M)-1], s[1][x >> M]) if (x & (1 << M)-1) in s[0] else z for x in b]); P = P+(abs(X.conj().T@v)**2).sum(0)
    n = sum(len(A)*len(B) for A, B in G); return np.sort(E[np.argsort(-P)[:n]])

def _vfitp_geo(bond, n):
    """hopping matrix (in the two local frames) and frames that belong to a bond specification: these are the input of my own diagonalisation"""
    import numpy as np
    from equipoise.downfolding import build_corundum_pair_hopping_matrix as f
    b = dict(bond); b.pop("geometry"); m = f(b.pop("cif", "corundum"), b.pop("shell_index"), n_orb=n, **b); return np.array(m["hopping_matrix_meV"]), m["site1_local_cubic_frame"], m["site2_local_cubic_frame"]

def _vfitp_cif(a, b, c, at):
    return "data_x\n_symmetry_space_group_name_H-M 'P 1'\n_cell_length_a %f\n_cell_length_b %f\n_cell_length_c %f\n_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\nloop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n_atom_site_occupancy\n" % (a, b, c)+"".join(f"{e}{i} {e} {x%1:.8f} {y%1:.8f} {z%1:.8f} 1.0\n" for i, (e, x, y, z) in enumerate(at))

def _vfitp_perov(phi, M="Ir"):
    """layered perovskite with octahedra rotated by +-phi about c (metal-metal 3.88 A, apical 2.05 A): a bond specification"""
    d = math.tan(math.radians(phi))/4; z = .25; at = [(M, 0, 0, 0), (M, .5, .5, 0)]+[("O", x, y, 0) for x, y in ((.25-d, .25+d), (.75+d, .75-d), (.25+d, .75+d), (.75-d, .25-d))]+[("O", x, x, s*z) for x in (0, .5) for s in (1, -1)]
    return dict(geometry="corundum_sk", cif=_vfitp_cif(3.88*2**.5, 3.88*2**.5, 8.2, at), shell_index=1, center_element=M, anion_element="O", V_pds_eV=-1.6, V_pdp_eV=.8)

def _vfitp_sw(N, h1, h2, T, V, sel, blk=None):
    """second-order pair levels for the product of the ion states sel on both sites (all charge-transfer multiplets, Hermitian mean of the two denominators); blk(i, j): only these products"""
    import numpy as np
    M = len(h1); ops = {}
    def ion(n, h): H, b = _vfitp_many(M, n, h, V); w, v = np.linalg.eigh(H); return w, v, {x: i for i, x in enumerate(b)}
    sg = lambda x, m: -1 if bin(x & ((1 << m)-1)).count("1") & 1 else 1; e = []; C = []
    for h in (h1, h2):
        w, v, b = ion(N, h); g = v[:, sel]; wp, vp, bp = ion(N+1, h); wm, vm, bm = ion(N-1, h); P = np.zeros((M, len(bp), len(sel)), complex); A = np.zeros((M, len(bm), len(sel)), complex)
        for x, i in b.items():
            for m in range(M):
                if x >> m & 1: A[m, bm[x ^ 1 << m]] += sg(x, m)*g[i]
                else: P[m, bp[x | 1 << m]] += sg(x, m)*g[i]
        e.append((w[sel], wp, wm)); C.append((np.einsum("xi,mxj->mij", vp.conj(), P), np.einsum("xi,mxj->mij", vm.conj(), A)))
    E = np.add.outer(e[0][0], e[1][0]).ravel(); H = np.diag(E).astype(complex)
    for W, D in ((sum(np.kron(C[0][0][p], np.tensordot(T[p], C[1][1], 1)) for p in range(M)), np.add.outer(e[0][1], e[1][2]).ravel()), (sum(np.kron(C[0][1][p], np.tensordot(T[p].conj(), C[1][0], 1)) for p in range(M)), np.add.outer(e[0][2], e[1][1]).ravel())):
        X = W/(D[:, None]-E[None]); H -= .5*(W.conj().T@X+X.conj().T@W)
    k = [i*len(sel)+j for i in range(len(sel)) for j in range(len(sel)) if blk is None or blk(i, j)]; return np.linalg.eigvalsh(H[np.ix_(k, k)])

def _vfitp_lev(a): import numpy as np; a = np.sort(np.asarray(a, float)); return a-a[0]

def _vfitp_str(a, d=3): return " ".join(f"{x:.{d}f}" for x in a)

def _vfitp_chain(S, bonds, gB, Hion=None):
    """open chain sum_i S_i.J_i.S_i+1 (+ q_i (S_i.S_i+1)^2) - muB gB.sum S + sum Hion: levels and mean <S> of the ground state"""
    import numpy as np
    s = _vfitp_spin(S); d = len(s[0]); L = len(bonds)+1; O = [[np.kron(np.kron(np.eye(d**i), x), np.eye(d**(L-i-1))) for x in s] for i in range(L)]; H = np.zeros((d**L,)*2, complex)
    for i, (J, q) in enumerate(bonds): X = sum(O[i][a]@O[i+1][a] for a in range(3)); H += sum(J[a][b]*O[i][a]@O[i+1][b] for a in range(3) for b in range(3) if abs(J[a][b]) > 1e-13)+(q*X@X if q else 0)
    for i in range(L): H -= .0578838180*sum(gB[a]*O[i][a] for a in range(3)); H += 0 if Hion is None else np.kron(np.kron(np.eye(d**i), Hion), np.eye(d**(L-i-1)))
    e, v = np.linalg.eigh(H); return e, np.array([sum((v[:, 0].conj()@O[i][a]@v[:, 0]).real for i in range(L))/L for a in range(3)])

def _vfitp_pipe(ion, keep, bonds, lat=None, obs=None, **k):
    from equipoise.downfolding import run_downfolding_pipeline as run
    return _vfitp_try(lambda: run([dict(stage="single_ion", **ion), dict(stage="project", keep=keep), dict(stage="exchange", bonds=bonds)]+([dict(stage="lattice", **lat)] if lat else [])+([dict(stage="observe", **obs)] if obs else []), strict=False))

_VFITP_IR = dict(shell="t2g5", U=1800., J_hund=250., soc=380.); _VFITP_NI = dict(shell="d8", U=6500., J_hund=850., soc=70.)

def _vfitp_lswt(n, bonds, f, a1, a2, N=24, S=.5, qs=None):
    """linear spin waves (Bogoliubov-Colpa) for classical directions n, E = sum S_i.J.S_j - f.S: classical energy and energy with zero-point motion per spin, moments, bands; mean over a shifted N x N mesh of the whole zone"""
    import numpy as np
    M = len(n); n = np.asarray(n, float); u = []
    for v in n: a = np.eye(3)[2 if abs(v[2]) < .9 else 0]; e = np.cross(a, v); e /= np.linalg.norm(e); u.append(e+1j*np.cross(v, e))
    B = 2*np.pi*np.linalg.inv(np.array([a1, a2])).T; t = (np.arange(N)+.5)/N; q = np.array([x*B[0]+y*B[1] for x in t for y in t]) if qs is None else np.asarray(qs, float); loc = n@f; D = np.zeros((len(q), 2*M, 2*M), complex); ecl = -S*(n@f).sum()
    for i, j, d, J in bonds:
        z = S*n[i]@J@n[j]; ecl += S*z; loc[i] -= z; loc[j] -= z; p = np.exp(1j*q@np.asarray(d)); x = S/2*(u[i]@J@u[j].conj())*p; y = S/2*(u[i]@J@u[j]); r = S/2*(u[i].conj()@J@u[j])*p
        D[:, i, j] += x; D[:, j, i] += x.conj(); D[:, M+i, M+j] += r; D[:, M+j, M+i] += r.conj(); D[:, i, M+j] += y*p; D[:, j, M+i] += y*p.conj(); D[:, M+j, i] += (y*p).conj(); D[:, M+i, j] += (y*p.conj()).conj()
    for k in range(2*M): D[:, k, k] += loc[k % M]+1e-11
    K = np.linalg.cholesky(D).conj().transpose(0, 2, 1); g = np.r_[np.ones(M), -np.ones(M)]; w, U = np.linalg.eigh((K*g)@K.conj().transpose(0, 2, 1)); T = np.linalg.solve(K, U*np.sqrt(abs(w))[:, None, :]); return ecl/M, ecl/M+.5*(w[:, M:].sum(1).mean()-loc.sum())/M, S-(abs(T[:, :M, :M])**2).sum(2).mean(0), w[:, M:]

def _vfitp_json(f):
    import json
    s = open(f, encoding="utf-8").read(); return json.loads(s) if f.endswith("json") else json.JSONDecoder().raw_decode(s[s.index("{", s.index("const DATA")):])[0]

def _vfitp_kag(D):
    import numpy as np
    a1, a2 = np.array([1., 0]), np.array([.5, 3**.5/2]); r = [0*a1, a1/2, a2/2]; J = np.eye(3)+D*np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 0.]]); return [(i, j, s*(r[j]-r[i]), J) for i, j in ((0, 1), (1, 2), (2, 0)) for s in (1, -1)], a1, a2

def _vfitp_sz0(n, N, h, T, V):
    """lowest levels of two ions of N electrons in n real orbitals without spin-orbit coupling, block S^z = 0 of the full pair space (every multiplet has one state there)"""
    import numpy as np, itertools
    M = 2*n; b = [sum(1 << i for i in c) for c in itertools.combinations(range(M), N)]; ix = {x: i for i, x in enumerate(b)}; D = len(b); X = np.zeros((M, M, D, D))     # X[p, q] = c+p c_q for one spin direction
    for i, x in enumerate(b):
        for q in range(M):
            for p in range(M):
                y = x ^ (1 << q)
                if x >> q & 1 and not y >> p & 1: X[p, q, ix[y | 1 << p], i] = (-1)**(bin(x & ((1 << q)-1)).count("1")+bin(y & ((1 << p)-1)).count("1"))
    W = np.zeros((M,)*4); W[:n, :n, :n, :n] = W[n:, n:, n:, n:] = V; o = np.zeros((M, M)); o[:n, :n] = o[n:, n:] = h; o[:n, n:] = -T; o[n:, :n] = -T.T
    Y = np.einsum("abcd,bdij->acij", W, X); one = np.einsum("pq,pqij->ij", o-.5*np.einsum("abbd->ad", W), X)+.5*np.einsum("acij,acjk->ik", X, Y); I = np.eye(D)     # c+a c+b c_d c_c = c+a c_c c+b c_d - delta_bc c+a c_d
    H = np.kron(one, I)+np.kron(I, one)+np.einsum("acij,ackl->ikjl", X, Y).reshape(D*D, D*D); return np.linalg.eigvalsh(H)

@check("V16-256", "docs/fluctuation_sc_dmft_results.json, superconductor tab: phase stiffness of the one-layer s- and d-wave states from my own gap equation and stiffness integral on a fine mesh, 5 % allowed; it cannot rise with temperature (control: the s-wave curve)")
def _():
    import numpy as np
    S = _vfitp_json("docs/fluctuation_sc_dmft_results.json")["tab4_nambu_sc"]["states"]; out = []; ok = True
    def mesh(n): x = np.pi*(np.arange(n)+.5)/n; X, Y = np.meshgrid(x, x, indexing="ij"); return np.cos(X), np.cos(Y), np.sin(X)
    def root(f, a, b, k):
        s = f(a) > 0
        for _ in range(k): c = (a+b)/2; a, b = (c, b) if (f(c) > 0) == s else (a, c)
        return (a+b)/2
    for key, dw in (("single_spp", 0), ("single_dwave", 1)):
        s = S[key]; Ti = s["kT_inst"]; c, d, _ = mesh(200); e = -2*(c+d)+.8*c*d; g = (c-d)/2 if dw else 1+0*c; E = lambda m, D: np.sqrt((e-m)**2+(D*g)**2)+1e-300; mu = lambda D, T: root(lambda m: (1-(e-m)/E(m, D)*np.tanh(E(m, D)/2/T)).mean()-.85, -7, 7, 30); P = lambda D, T: (lambda x: (g*g*np.tanh(x/2/T)/2/x).mean())(E(mu(D, T), D)); V = 1/P(1e-9, Ti); v = s["phase_stiffness_over_kBTinst"][:5]; ex = []
        for t in s["bkt_T_over_Tinst"][:5]:
            T = t*Ti; D = root(lambda D: V*P(D, T)-1, 1e-6, 1., 18); m = mu(D, T); C, F, Z = mesh(600); x = -2*(C+F)+.8*C*F-m; q = np.sqrt(x*x+(D*((C-F)/2 if dw else 1))**2)+1e-300; ex.append((.25*(2*C-.8*C*F)*(1-x/q*np.tanh(q/2/T))-.5*(2*Z-.8*Z*F)**2*.25/T/np.cosh(np.minimum(q/2/T, 300))**2).mean()/Ti)
        ok &= all(abs(a/b-1) < .05 for a, b in zip(v, ex)) and all(b <= 1.002*a for a, b in zip(v, v[1:])); out.append(f"{'d' if dw else 's'} wave: {_vfitp_str(v)} (exact {_vfitp_str(ex)})")
    return ok, "stiffness / T_inst; "+"; ".join(out)

@check("V16-257", "docs/spin_wave_explorer.html, ground-state energy and ordered moment of the linear spin-wave models: my own Bogoliubov code averaged over the whole Brillouin zone (triangular 120 degrees: E = -0.5388 J, moment 0.239, also Jolicoeur and Le Guillou, PRB 40, 2727); the moment of a spin 1/2 lies between 0 and 1/2; the classical energies are the control")
def _():
    import numpy as np
    m = _vfitp_json("docs/spin_wave_explorer.html")["lswt_models"]; s3 = 3**.5; a, b = np.array([1., 0]), np.array([.5, s3/2]); n120 = [[math.cos(t), math.sin(t), 0] for t in (0, 2*math.pi/3, 4*math.pi/3)]; pos = [(0, 0), (1, 0), (0, 1)]
    tri = lambda Jz: ([(l, (p+d-q-e) % 3, d*a+e*b, np.diag([1., 1, Jz])) for l, (p, q) in enumerate(pos) for d, e in ((1, 0), (0, 1), (-1, 1))], a+b, 2*a-b); c = math.sqrt(1-.16); sq = ([(0, 1, np.array(d, float), np.eye(3)) for d in ((1, 0), (-1, 0), (0, 1), (0, -1))], np.array([1., 1]), np.array([1., -1])); z = np.array([0, 0, 1.]); out = []; ok = True
    for k, n, (B, A1, A2), f in (("tri_120", n120, tri(1.), 0*z), ("tri_uud", [z, z, -z], tri(1.15), 1.725*z), ("kag_flat", n120, _vfitp_kag(0.), 0*z), ("sq_cant", [[c, 0, .4], [-c, 0, .4]], sq, 1.6*z)):
        r = _vfitp_lswt(n, B, f, A1, A2, 36); p = m[k]; g = abs(p["e_cl"]-r[0]) < 1e-5 and abs(p["e_lswt"]-r[1]) < 3e-3; mo = p["m_ord"]; g2 = (mo is None or 0 <= mo <= .5) if k == "kag_flat" else mo is not None and min(abs(mo-x) for x in [r[2].mean(), *r[2]]) < .015
        ok &= g and g2; out.append(f"{k}: E {p['e_lswt']:.4f} (exact {r[1]:.4f}), moment {mo if mo is None else round(mo, 3)}"+("" if k == "kag_flat" else f" (exact {r[2].mean():.3f})"))
    return ok, "; ".join(out)

@check("V16-258", "docs/spin_wave_explorer.html, kagome lattice with Dzyaloshinskii-Moriya interaction D_z = 0.18 J of the same sense on all triangles: classical energy -(J + sqrt(3) D_z)/4 per spin, energy, moment and bands at K and M from my own Bogoliubov code; the flat band is lifted (text of the page); control: the panel without D_z has the flat band at 0")
def _():
    import numpy as np
    m = _vfitp_json("docs/spin_wave_explorer.html")["lswt_models"]; n = [[math.cos(t), math.sin(t), 0] for t in (0, 2*math.pi/3, 4*math.pi/3)]; f = np.zeros(3); p = m["kag_dm"]
    def at(q):
        b = np.array(q["bands"]); b = b if b.shape[1] == 3 else b.T; i = [int(t["idx"] if isinstance(t, dict) else t[0]) for t in q["ticks"]]; return np.sort(b[i], axis=1)
    B, a1, a2 = _vfitp_kag(-.18); r = _vfitp_lswt(n, B, f, a1, a2, 36); G = 2*np.pi*np.linalg.inv(np.array([a1, a2])).T; w = np.sort(_vfitp_lswt(n, B, f, a1, a2, qs=[[4*np.pi/3, 0], G[1]/2])[3], axis=1); v = at(p)[1:3]
    ok = abs(p["e_cl"]+(1+3**.5*.18)/4) < 1e-4 and abs(p["e_lswt"]-r[1]) < 3e-3 and abs(p["m_ord"]-r[2].mean()) < .015 and abs(v-w).max() < .01 and abs(at(m["kag_flat"])[:, 0]).max() < 1e-3
    return ok, f"classical energy {p['e_cl']:.4f} (exact {-(1+3**.5*.18)/4:.4f}), E {p['e_lswt']:.4f} ({r[1]:.4f}), moment {p['m_ord']:.3f} ({r[2].mean():.3f}), bands at K {_vfitp_str(v[0])} ({_vfitp_str(w[0])}), at M {_vfitp_str(v[1])} ({_vfitp_str(w[1])})"

@check("V16-259", "docs/kitaev_magnetic_field_camps_results.json, 24 spins: energies and fluxes from two independent own programs for the full 2^24 space (variance per spin below 2e-7 at h = 0.73 and 0.80; at 0.76 an upper bound of the energy); a point that is more than 2e-4 per spin above the exact energy must be recomputed or carry converged = false; control: the energy must not lie below the exact one")
def _():
    s = {round(r["h"], 2): r for r in _vfitp_json("docs/kitaev_magnetic_field_camps_results.json")["scan_24"]}; out = []; ok = True
    for h, e, f in ((.73, -.8553620, .2207), (.76, -.8652517, None), (.80, -.8795417, .1628)):
        r = s[h]; d = r["energy_per_spin"]-e; ok &= (d > -1e-6 or f is None) and (r.get("converged") is False or (d < 2e-4 and (f is None or abs(r["flux"]-f) < .02))); out.append(f"h = {h}: E {r['energy_per_spin']:.6f} (exact {'below ' if f is None else ''}{e:.6f}), flux {r['flux']:.3f}"+("" if f is None else f" ({f:.3f})")+f", converged {r.get('converged', 'not stated')}")
    return ok, "; ".join(out)

@check("V16-260", "docs/spectroscopy_arpes_rixs_results.json, comparison of continuation methods: a continued spectrum must give back the Matsubara data it was made from (a spectrum broadened by eta gives G(i omega_n + i eta)); data and exact curve from my own diagonalisation of the four-site impurity model; allowed: five times the rounding of the published exact curve; controls: exact, Nevanlinna and Pade curve")
def _():
    import numpy as np
    J = _vfitp_json("docs/spectroscopy_arpes_rixs_results.json")["tab1"]["continuation"]; w = np.array(J["omegas_meV"]); dw = np.gradient(w); eta = J["eta_meV"]; T = J["temperature_K"]*KB*1e3; wn = np.pi*T*(2*np.arange(J["n_matsubara"])+1); h = np.kron(np.array([[-1.6, .55, 0, 0], [.55, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]]), np.eye(2))
    V = np.zeros((4,)*4); V[0, 0, 0, 0] = J["U_f_meV"]; Z = {}
    for N in range(9): H, b = _vfitp_many(8, N, h, V); e, v = np.linalg.eigh(H); Z[N] = (e, v, {s: i for i, s in enumerate(b)}, b)
    e0 = min(z[0][0] for z in Z.values()); part = sum(np.exp(-(z[0]-e0)/T).sum() for z in Z.values())
    def G(x):
        y = np.zeros(len(x), complex)
        for N in range(8):
            (ea, va, ia, ba), (eb, vb, ib, bb) = Z[N], Z[N+1]; C = np.zeros((len(ba), len(bb)))
            for s, i in ib.items():
                if s & 1: C[ia[s ^ 1], i] = 1.
            M = abs(va.conj().T@C@vb)**2*np.add.outer(np.exp(-(ea-e0)/T), np.exp(-(eb-e0)/T))/part; d = np.subtract.outer(ea, eb); k = M > 1e-14; y += (M[k]/(x[:, None]+d[k])).sum(1)
        return y
    ex = -G(w+1j*eta).imag/np.pi; F = lambda a: (dw*np.asarray(a, float)/(1j*wn[:, None]-w)).sum(1); n = np.linalg.norm(G(1j*(wn+eta))); r = {k: np.linalg.norm(F(J[k])-F(ex))/n for k in ("exact_lehmann", "nevanlinna", "pade", "maxent")}; L = {k: (dw*abs(np.array(J[k])-ex)).sum() for k in ("nevanlinna", "pade", "maxent")}
    ok = r["exact_lehmann"] < 1e-4 and all(v < 5*r["exact_lehmann"] for v in r.values()) and all(abs(L[k]-J["l1_"+k]) < 2e-3 for k in L); return ok, "relative misfit to the data: "+", ".join(f"{k} {v:.1e}" for k, v in r.items())+"; distance to the exact curve: "+", ".join(f"{k} {v:.3f} (page {J['l1_'+k]:.3f})" for k, v in L.items())

@check("V16-261", "docs/kitaev_magnetic_field_camps_results.json, 18 spins: gap_converged may be true only if the CAMPS gap is near the exact gap; at h = 0 the exact gap is 0, because each open edge has three unpaired Majorana operators whose products commute with H and not with each other; controls: the other field values against the exact diagonalisation in the same record")
def _():
    out = []; ok = True; n = 0
    for r in _vfitp_json("docs/kitaev_magnetic_field_camps_results.json")["scan_18"]:
        ex = 0. if r["h"] == 0 else r["ed_gap"]; bad = bool(r["gap_converged"]) and not abs(r["camps_gap"]-ex) <= max(1e-3, ex); n += bool(r["gap_converged"]); ok &= not bad
        if bad: out.append(f"h = {r['h']}: gap {r['camps_gap']:.4f} marked as converged (exact {ex:.4f})")
    return ok and n > 0, "; ".join(out+[f"{n} points marked as converged"])

@check("V16-262", "standard errors when the parameters differ by many powers of ten: exact regression (Arrhenius law tau0 exp(U/T) with tau0 of 1e-11 s and less, logarithmic residual; straight line against a frequency in Hz; control: tau0 = 1e-9 s)")
def _():
    import numpy as np
    g = np.random.default_rng(1602); T = np.linspace(8, 20, 11); out = []; ok = True; arr = lambda x, p: p["tau0"]*np.exp(p["U"]/x); tr = 10**_vfitp_rng(2).uniform(-14, -11.3)
    for t0, U, sg in ((1e-9, 210., 0), (1e-11, 210., 0), (4e-13, 180., 1), (tr, 200., 1)):
        y = t0*np.exp(U/T+.04*g.normal(size=11)); c, se, _ = _vfitp_wls(np.column_stack([np.ones(11), 1/T]), np.log(y), .04*np.ones(11) if sg else None); d = {"x": T, "y": y, "model": arr, **({"sigma": .04*y} if sg else {})}
        r = _vfitp_fit({"tau0": {"init": 2*t0}, "U": {"init": .95*U}}, [d], residual="log"); e = (r.standard_errors["U"]/se[1], r.standard_errors["tau0"]/r.parameters["tau0"]/se[0]); ok &= all(abs(q-1) < .05 for q in e); out.append(f"tau0 = {t0:.0e} s: error of U {r.standard_errors['U']:.3g} K (exact {se[1]:.3g}), relative error of tau0 {e[1]*se[0]:.3g} (exact {se[0]:.3g})")
    f = np.linspace(1e13, 9e13, 15); y = 2.+3e-14*f+.02*g.normal(size=15); c, se, _ = _vfitp_wls(np.column_stack([np.ones(15), f]), y, .02*np.ones(15)); r = _vfitp_fit({"a": {"init": 1.}, "b": {"init": 2e-14}}, [{"x": f, "y": y, "sigma": .02*np.ones(15), "model": lambda x, p: p["a"]+p["b"]*x}]); q = r.standard_errors["a"]; ok &= abs(q/se[0]-1) < .05 and abs(r.standard_errors["b"]/se[1]-1) < .05
    return ok, "; ".join(out)+f"; line against Hz: error of the offset {q:.3g} (exact {se[0]:.3g})"

@check("V16-263", "a bound of 0 on a parameter that is small in its unit must not hold it at the start value: exact regression, which lies inside the bound (Arrhenius law with tau0 of 1e-12 s and less, also with max = 1 s, a small negative amplitude with max = 0, a Curie constant per ion in SI units; control: the same fit without the bound)")
def _():
    import numpy as np
    g = np.random.default_rng(1603); rr = _vfitp_rng(3); T = np.linspace(8, 20, 11); out = []; ok = True; arr = lambda x, p: p["tau0"]*np.exp(p["U"]/x)
    for t0, U, f in ((4e-13, 210., 3.), (1e-13, 1100./6, 5.), (10**rr.uniform(-15, -12.5), 200., rr.uniform(2., 6.))):
        y = t0*np.exp(U/T+.04*g.normal(size=11)); c, se, _ = _vfitp_wls(np.column_stack([np.ones(11), 1/T]), np.log(y)); res = []
        for lim in ({"min": 0.}, {"min": 0., "max": 1.}, {}):
            r = _vfitp_fit({"tau0": {"init": f*t0, **lim}, "U": {"init": .9*U}}, [{"x": T, "y": y, "model": arr}], residual="log"); res.append((r.parameters["tau0"], r.parameters["U"])); ok &= abs(res[-1][1]-c[1]) < .05*se[1] and abs(math.log(res[-1][0])-c[0]) < .05*se[0]
        out.append(f"tau0 with min 0: {res[0][0]:.3g} s, U {res[0][1]:.2f}; with min 0 and max 1: {res[1][0]:.3g}, {res[1][1]:.2f}; without {res[2][0]:.3g}, {res[2][1]:.2f} (exact {math.exp(c[0]):.3g}, {c[1]:.2f}+-{se[1]:.2g})")
    x = np.linspace(5, 300, 20)
    for nm, u, sgn, lim in (("amplitude with max 0", 1e-14, -1, "max"), ("Curie constant with min 0", 1e-29, 1, "min")):     # data of order 1, only the parameter is small in its unit
        y = (sgn*4/x+.05)*(1+.01*g.normal(size=20)); s = .01*abs(y); c, se, _ = _vfitp_wls(np.column_stack([1/x, np.ones(20)]), y, s)
        r = _vfitp_fit({"C": {"init": sgn*9*u, lim: 0.}, "c0": {"init": .1}}, [{"x": x, "y": y, "sigma": s, "model": lambda x, p, u=u: p["C"]/u/x+p["c0"]}]); v = r.parameters["C"]/u; ok &= abs(v-c[0]) < .05*se[0]; out.append(f"{nm}: {v:.4f}e{math.log10(u):.0f} (exact {c[0]:.4f}+-{se[0]:.1g})")
    return ok, "; ".join(out)

@check("V16-264", "Knight shift and quadrupole tensors from three rotations with 1 kHz noise: the tensors that made the data (own diagonalisation of the nuclear Hamiltonian, 63Cu and 27Al, 9 angles per axis, up to the sign of nu_Q); for up to two of the four crystals the fit may instead report that it failed (converged = False or a warning that the control does not give)")
def _():
    import numpy as np
    from equipoise.fitting import fit_rotation_pattern_tensors
    out = []; ok = True; a = np.radians(np.arange(9)*20.); kk = int(_vfitp_rng(6).integers(10**6))
    def run(iso, I, gam, key):
        g = np.random.default_rng(key); K, Q = [(m+m.T)/2 for m in (g.normal(size=(3, 3))*1e-3, g.normal(size=(3, 3))*.5)]; Q -= np.trace(Q)/3*np.eye(3); S = _vfitp_spin(I); H0 = np.einsum("ab,aij,bjk->ik", Q, S, S)/3; sw = []
        for i in range(3):
            u, v = np.eye(3)[(i+1) % 3], np.eye(3)[(i+2) % 3]; B = 9.*(np.outer(np.cos(a), u)+np.outer(np.sin(a), v)); f = np.sort(np.diff(np.linalg.eigvalsh(H0-gam*np.einsum("na,ab,bij->nij", B, np.eye(3)+K, S)), axis=1), axis=1)
            sw.append(dict(angles_deg=np.degrees(a), rotation_axis=np.eye(3)[i], initial_direction=u, b_ext_T=9., frequencies_MHz=f+1e-3*g.normal(size=f.shape)))
        r = fit_rotation_pattern_tensors(iso, sw); t = r["certificate"]; q = np.array(r["nu_Q_tensor_MHz"]); return min(abs(q-Q).max(), abs(q+Q).max()), abs(np.array(r["K_tensor"])-K).max(), t, t.standard_errors["nu_Q_xx"]
    right = 0; c, l = 42.5763855*.26515473, 42.5763855*.26056859     # MHz/T of 63Cu and 27Al in the IUPAC reference compounds: Xi times the proton frequency in TMS
    for nm, iso, I, gam, key, ctl in (("63Cu, control", "63Cu", 1.5, c, [1, 3], 1), ("63Cu", "63Cu", 1.5, c, [1, 4], 0), ("63Cu, second crystal", "63Cu", 1.5, c, [1, 11], 0), ("63Cu, random crystal", "63Cu", 1.5, c, [2, kk], 0), ("27Al", "27Al", 2.5, l, [3, 7], 0)):
        e, k, t, se = run(iso, I, gam, key); good = e < .01 and k < 1e-4; W = _vfitp_txt(t.warnings); usual = W if ctl else usual; told = not t.converged or bool(W-usual); ok &= t.converged and good if ctl else good or told; right += good and not ctl; out.append(f"{nm}: largest error of nu_Q {e:.4f} MHz (quoted {se:.4f})"+(", reported" if told else ""))
    return ok and right > 1, "; ".join(out)+" (noise 0.001)"

@check("V16-265", "logarithmic residual, a Gaussian prior and no error bars: closed-form log-linear MAP estimate with the noise of the data-only regression, the same for every unit of y (decay A exp(-k x) and power law A T^n; control: linear residual)")
def _():
    import numpy as np
    g = np.random.default_rng(1601); x = np.linspace(.5, 6, 12); T = np.geomspace(4, 60, 14); out = []; ok = True; ur = 10**_vfitp_rng(1).uniform(-6, 6)
    cases = [("decay", x, np.exp(-.8*x+.012*g.normal(size=12))*3, -x, lambda x, p: p["A"]*np.exp(-p["k"]*x), "k", .6, .90, .05), ("power law", T, 2e-3*T**4.6*np.exp(.05*g.normal(size=14)), np.log(T), lambda x, p: p["A"]*x**p["k"], "k", 4., 5., .1)]
    for nm, t, y, col, mod, key, k0, mu, sp in cases:
        A = np.column_stack([np.ones(len(t)), col]); (la, _), _, v = _vfitp_wls(A, np.log(y)); c, se, _ = _vfitp_wls(np.vstack([A/v**.5, [0, 1/sp]]), np.r_[np.log(y)/v**.5, mu/sp], np.ones(len(t)+1)); res = []
        for u in (1e-4, 1., 1e4, ur):
            r = _vfitp_fit({"A": {"init": 1.3*u*math.exp(la)}, "k": {"init": k0}}, [{"x": t, "y": y*u, "model": mod}], residual="log", priors={"k": {"mean": mu, "sigma": sp}}); k, e = r.parameters["k"], r.standard_errors["k"]; res.append(f"{k:.4f}+-{e:.1g}"); ok &= abs(k-c[1]) < 1.*se[1] and .6*se[1] < e < 1.6*se[1]
        out.append(f"{nm}, unit 1e-4, 1, 1e4, {ur:.1e}: {', '.join(res)} (exact {c[1]:.4f}+-{se[1]:.1g})")
    y = 1.5+.7*x+.03*g.normal(size=12); A = np.column_stack([np.ones(12), x]); v = _vfitp_wls(A, y)[2]; c, se, _ = _vfitp_wls(np.vstack([A/v**.5, [0, 1/.02]]), np.r_[y/v**.5, .75/.02], np.ones(13)); r = _vfitp_fit({"a": {"init": 1.}, "b": {"init": 1.}}, [{"x": x, "y": y, "model": lambda x, p: p["a"]+p["b"]*x}], priors={"b": {"mean": .75, "sigma": .02}}); ok &= abs(r.parameters["b"]-c[1]) < se[1]
    return ok, "; ".join(out)+f"; linear {r.parameters['b']:.4f} (exact {c[1]:.4f})"

@check("V16-266", "error bars of small numbers keep their weights: closed-form weighted regression in units from 1e-6 to 1e-24 (straight line with error bars 0.3 and 0.01; values, standard and relative errors, correlation), and m0 tanh(B/B0) for a moment per ion in emu against the same data in Bohr magnetons (own Gauss-Newton fit)")
def _():
    import numpy as np
    g = np.random.default_rng(1604); x = np.linspace(0, 10, 12); s = np.where(np.arange(12) % 3 == 0, .01, .3); y = 2+.7*x+s*g.normal(size=12); A = np.column_stack([np.ones(12), x]); c, se, _ = _vfitp_wls(A, y, s); rho = np.linalg.inv((A/s[:, None]).T@(A/s[:, None]))[0, 1]/se[0]/se[1]; out = []; ok = True
    for u in (1e-6, 1e-15, 1.6e-22, 10**_vfitp_rng(4).uniform(-24, -15.5)):
        r = _vfitp_fit({"a": {"init": u}, "b": {"init": u}}, [{"x": x, "y": y*u, "sigma": s*u, "model": lambda x, p: p["a"]+p["b"]*x}]); a, b, e = r.parameters["a"]/u, r.parameters["b"]/u, r.standard_errors["b"]/u; ok &= abs(a-c[0]) < .05*se[0] and abs(b-c[1]) < .05*se[1] and abs(e/se[1]-1) < .05; q, k = r.relative_standard_errors["b"], r.correlation_matrix[0][1]; ok &= abs(q*c[1]/se[1]-1) < .05 and abs(k-rho) < .02; out.append(f"unit {u:.1e}: a {a:.4f}, b {b:.4f}+-{e:.2g}, relative error of b {q:.2g}, correlation {k:.3f}")
    B = np.linspace(.5, 9, 15); sm = np.where(np.arange(15) % 4 == 0, .004, .15); m = 1.7*np.tanh(B/3.)+sm*g.normal(size=15); p = np.array([1.5, 2.5]); f = lambda p: p[0]*np.tanh(B/p[1])
    for _ in range(60): J = np.column_stack([np.tanh(B/p[1]), -p[0]*B/p[1]**2/np.cosh(B/p[1])**2]); p = p+_vfitp_wls(J, m-f(p), sm)[0]
    e = _vfitp_wls(J, m-f(p), sm)[1]; u = 9.274e-21; r = _vfitp_fit({"m0": {"init": 1.5*u}, "B0": {"init": 2.5}}, [{"x": B, "y": m*u, "sigma": sm*u, "model": lambda x, q: q["m0"]*np.tanh(x/q["B0"])}]); ok &= abs(r.parameters["B0"]-p[1]) < .05*e[1]
    return ok, "; ".join(out)+f" (exact a {c[0]:.4f}, b {c[1]:.4f}+-{se[1]:.2g}, {se[1]/c[1]:.2g}, {rho:.3f}); moment in emu: B0 {r.parameters['B0']:.4f} T (exact {p[1]:.4f}+-{e[1]:.2g})"

@check("V16-267", "a well-measured parameter whose best value or start value is 0 must be fitted, not refused: closed-form weighted regression (offset of a line, Pauli term of a Curie law, sine term of an NMR rotation in Hz); allowed deviation: one standard error; controls: two parameters that enter only as a product, and a parameter that the model does not use, stay refused")
def _():
    import numpy as np
    from equipoise.fitting import FitRefusalError
    g = np.random.default_rng(1605); q = _vfitp_rng(5); x = np.linspace(0, 1, 25); T = np.linspace(5, 300, 40); th = np.linspace(0, np.pi, 37); R = np.column_stack([np.ones(37), np.cos(2*th), np.sin(2*th)]); L = np.column_stack([np.ones(25), x]); C = np.column_stack([np.ones(40), 1/T]); out = []; ok = True; sl = q.uniform(1, 9)
    for nm, A, t, sg, i0 in (("line, noise 1e-8", L, [0, 2.], 1e-8, [.01, 1.]), (f"line, slope {sl:.2f}, noise 1e-8", L, [0, sl], 1e-8, [.1, 1.]), ("Curie law, no noise", C, [0, .375], 0, [1e-4, .3]), ("rotation, 10 Hz", R, [144.2e6, 21e3, 0], 10., [144.2e6, 1e4, 1e3]), ("rotation, start 0", R, [144.2e6, 21e3, 5e3], 100., [144.2e6, 0., 0.])):
        n = len(A); y = A@np.array(t, float)+sg*g.normal(size=n); s = np.full(n, sg or 1e-6); c, se, _ = _vfitp_wls(A, y, s); K = [f"p{i}" for i in range(len(t))]
        r, _, why = _vfitp_try(lambda: _vfitp_fit({k: {"init": float(i)} for k, i in zip(K, i0)}, [{"x": np.arange(n)*1., "y": y, "model": lambda x, p: A@np.array([p[k] for k in K]), **({"sigma": s} if sg else {})}])); j = K[2] if "10 Hz" in nm else K[1] if "start" in nm else K[0]; i = int(j[1])
        ok &= r is not None and all(abs(r.parameters[k]-c[a]) < 1*se[a] for a, k in enumerate(K)); out.append(f"{nm}: "+(why or f"{r.parameters[j]:.3g}")+f" (exact {c[i]:.2g}+-{se[i]:.1g})")
    for nm, mod in (("product a*b", lambda x, p: p["a"]*p["b"]*x), ("b not used by the model", lambda x, p: p["a"]*x)):
        try: _vfitp_fit({"a": {"init": 1.}, "b": {"init": 2.}}, [{"x": x, "y": 3*x+.01*g.normal(size=25), "model": mod}]); out.append(f"{nm}: accepted"); ok = False
        except FitRefusalError: out.append(f"{nm}: refused")
    return ok, "; ".join(out)

@check("V16-268", "multi-start certificate: starts that are counted as one solution must have the same parameters, whatever the unit of y (y = A sin(w x), and one peak fitted to data with two peaks, unweighted, units 1 and 1e-8 and smaller); starts that reach the same solution must be counted also for data without noise (control); no start can have converged after one iteration")
def _():
    import numpy as np
    g = np.random.default_rng(1607); x = np.linspace(0, 5, 30); out = []; ok = True; ur = 10**_vfitp_rng(7).uniform(-12, -8)
    for nm, f, w0, w, i0 in (("sin", lambda x, p: p["A"]*np.sin(p["w"]*x), 2., 2., 1.6), ("two bumps", lambda x, p: p["A"]*np.exp(-8*(x-p["w"])**2), 1., 1., 1.75)):
        y = (f(x, {"A": 1., "w": w0}) if nm == "sin" else np.exp(-8*(x-1)**2)+.6*np.exp(-8*(x-3.2)**2))+.05*g.normal(size=30); res = []
        for u in (1., 1e-8, ur): r = _vfitp_fit({"A": {"init": .8*u}, "w": {"init": i0 if nm == "sin" else 2.2}}, [{"x": x, "y": y*u, "model": f}], n_starts=12); res.append((r.n_starts_converged, r.multistart_dispersion["w"], r.standard_errors["w"]))
        ok &= res[0][0] >= 2 and all(1 <= n <= 12 and (n == 1 or d < 3*s) for n, d, s in res); out.append(f"{nm}: unit 1, 1e-8, {ur:.0e}: "+", ".join(f"{n} of 12 starts agree, spread of w {d if d is None else format(d, '.2g')} (error bar {s:.2g})" for n, d, s in res))
    sine = [{"x": x, "y": np.sin(2*x), "model": lambda x, p: p["A"]*np.sin(p["w"]*x)}]; e = _vfitp_fit({"A": {"init": .8}, "w": {"init": 1.6}}, sine, n_starts=12); ok &= e.n_starts_converged >= 2 and e.multistart_dispersion["w"] < 1e-6; out.append(f"sin without noise: {e.n_starts_converged} of 12 starts agree")
    r = _vfitp_fit({"A": {"init": .3}, "w": {"init": 1.2}}, sine, n_starts=8, max_iter=1); ok &= r.converged or r.n_starts_converged == 0
    return ok, "; ".join(out)+f"; one iteration: converged {r.converged}, starts converged {r.n_starts_converged} of 8"

@check("V16-269", "label '4A2 ZFS 2D': signed 2D = E(+-3/2) - E(+-1/2) from my own d3 multiplet calculation, the doublets told apart by <Sz^2>; the spin-orbit constant fitted to that one value must be the constant that gave it (easy plane as control, easy axis along z and along x, d5 and d8 with 2D from the spin Hamiltonian; for d5 and d8, which have no 4A2 ground term, refusal ok)")
def _():
    import numpy as np
    out = []; ok = True; tr = float(_vfitp_rng(8).uniform(150, 280))
    for nm, sh, N, S, soc, tq, tet, ctl in (("Cr3+, control", "Cr3+", 3, 1.5, 30., 2100., -400., 1), ("Cr3+", "Cr3+", 3, 1.5, 30., 2100., 200., 0), ("Cr3+, random field", "Cr3+", 3, 1.5, 30., 2100., tr, 0), ("Cr3+, axis x", "Cr3+", 3, 1.5, 30., 2100., 200., 0), ("d5", "d5", 5, 2.5, 45., 1300., 200., 0), ("Ni2+", "Ni2+", 8, 1., 45., 1100., 100., 0)):
        e, z = _vfitp_d3(N, 90., 370., soc, tq, tet, tet); n = int(2*S+1); q = np.round(np.sqrt(z[:n])*2)/2; q = q*q-S*(S+1)/3; D2 = 2*float(e[:n]@q/(q@q))*8.0655439
        c = {"10Dq": tq, "racah_B": 90., "racah_C": 370., "tetragonal": tet}
        if "axis x" in nm: a, b = np.array([.5, 3**.5/2]), np.array([3**.5/2, -.5]); h = np.diag([2*tet/3, -tet/3, -tet/3, 0, 0])+tq*np.diag([-.4, -.4, -.4, .6, .6]); h[3:, 3:] += tet/2*(np.outer(a, a)-np.outer(b, b)); c = {"matrix": h, "racah_B": 90., "racah_C": 370.}     # the same ion turned: orbitals y2-z2 and 3x2-r2
        r, _, why = _vfitp_try(lambda: _vfitp_fit({"soc": {"init": 1.15*soc}}, [{"labels": ["4A2 ZFS 2D"], "y": [D2], "model": {"shell": sh, "soc": soc, "crystal_field": c}}], max_iter=7)); v = r.parameters["soc"] if r is not None else None
        ok &= (r is None and N != 3) or (v is not None and abs(v/soc-1) < (.01 if N == 3 else .04)); out.append(f"{nm}, tetragonal field {tet:.0f} meV, 2D = {D2:.4f} cm^-1: "+(f"soc = {v:.2f} (exact {soc:.0f}) meV" if v is not None else "refused"))
    return ok, "; ".join(out)

@check("V16-270", "two data sets, error bars on only one of them: the fitted values expressed in the unit of the data must be the same in every unit and within 10 % of the fit with all error bars (dimensional analysis; Curie law and straight line, units 1e-3, 1, 1e3 and a random one); refusal or a warning that the control does not give ok; control: error bars on both sets, closed-form regression")
def _():
    import numpy as np
    g = np.random.default_rng(1609); x = np.linspace(1, 9, 12); ur = 10**_vfitp_rng(9).uniform(-6, 6); out = []; ok = True
    for nm, col, a in (("Curie law", 1/x, 3.), ("line through 0", x, .4)):
        y1, y2 = a*col*(1+.03*g.normal(size=12)), 1.4*a*col+.2*a*g.normal(size=12); s = .03*a*col; mod = lambda x, p, col=col: p["a"]*col
        fit = lambda u, both: _vfitp_try(lambda: _vfitp_fit({"a": {"init": .7*a*u}}, [{"name": "1", "x": x, "y": y1*u, "sigma": s*u, "model": mod}, {"name": "2", "x": x, "y": y2*u, "model": mod, **({"sigma": .2*a*u*np.ones(12)} if both else {})}]))
        c = _vfitp_wls(np.r_[col, col][:, None], np.r_[y1, y2], np.r_[s, .2*a*np.ones(12)])[0][0]; r, w, _ = fit(1e3, 1); usual = _vfitp_txt(list(r.warnings)+w); ok &= abs(r.parameters["a"]/1e3/c-1) < 1e-4; res = []; told = True
        for u in (1e-3, 1., 1e3, ur): r, w, why = fit(u, 0); told &= r is None or bool(_vfitp_txt(list(r.warnings)+w)-usual); res.append(None if r is None else r.parameters["a"]/u)
        v = [q for q in res if q is not None]; same = len(v) == 4 and max(v)-min(v) < .005*a and abs(v[0]/c-1) < .1; ok &= same or told; out.append(f"{nm}: a/unit = "+", ".join("refused" if q is None else f"{q:.4f}" for q in res)+f" for the units 1e-3, 1, 1e3, {ur:.1e}"+("" if told else ", no warning")+f" (with both error bars {c:.4f})")
    return ok, "; ".join(out)

@check("V16-271", "load_dataset, rules for leaving out or keeping rows: the rows that remain are those of the rule read literally, counted by hand; a rule that cannot be read must be refused, not match nothing (refusal ok for '> 2,000', '=> 2' and '>= 2 and < 4', not for the five controls: a truth value, a number, two with text, and the documented use of the column `saturated` when the column of the rule is absent)")
def _():
    from equipoise.fitting import load_dataset
    q = _vfitp_rng(10); I = [100, 2500, 900, 4000, int(q.integers(2001, 9000)), int(q.integers(1, 1999))]; sat = [i > 2000 for i in I]; n = [1, 2, 3, 4, 5, 2]; up = [k % 3 > 0 for k in range(6)]; csv = "T_K,I,saturated,bad,n,dir\n"+"\n".join(f"{k+1},{i},{str(s).lower()},{str(s).lower()},{m},{'tup' if u else 'tdown'}" for k, (i, s, m, u) in enumerate(zip(I, sat, n, up)))
    good = [k+1. for k in range(6) if not sat[k]]; sat_ = [k+1. for k in range(6) if sat[k]]; out = []; ok = True
    for key, how, rule, exp, ref in (("exclude", "bad", "== true", good, 0), ("exclude", "I", "> 2000", good, 0), ("exclude", "dir", "== tup", [1., 4.], 0), ("include", "dir", "tup", [2., 3., 5., 6.], 0), ("exclude", "saturated", "I2 > 2000", good, 0), ("exclude", "saturated", "== false", sat_, 0), ("exclude", "saturated", "!= true", sat_, 0), ("exclude", "saturated", "false", sat_, 0), ("exclude", "I", "> 2,000", good, 1), ("exclude", "I", "=> 2000", good, 1), ("exclude", "n", ">= 2 and < 4", [1., 4., 5.], 1), ("include", "I", "> 2,000", sat_, 1)):
        d, w, why = _vfitp_try(lambda: load_dataset({"name": "d", "csv_text": csv, key: {how: rule}})); r = None if d is None else [z["T_K"] for z in d.rows]; g = r == exp or (r is None and ref == 1); ok &= g
        out.append(f"{key} {how} '{rule}': "+("refused" if r is None else f"{len(r)} rows")+("" if g else f" (exact {len(exp)})"))
    return ok, "; ".join(out)

@check("V16-272", "misspelled entries of a fit specification (sigma of a data set, group_col, residual of a data set or a dictionary in its place, 'prior' for 'priors', prior_mean without prior_sigma) must be refused or named in a warning, or act like the right spelling: closed-form results of the fit that was asked for; control: the right spelling")
def _():
    import numpy as np
    g = np.random.default_rng(1611); t = float(_vfitp_rng(11).uniform(1.5, 4.)); x = np.linspace(1, 8, 10); s = np.where(np.arange(10) % 3 == 0, .01, .6); y = t*x+s*g.normal(size=10); C = x[:, None]; M = lambda x, p: p["a"]*x; P = {"a": {"init": 1.}}; out = []; ok = True
    w = _vfitp_wls(C, y, s)[0][0]; mu, sp = .8*t, .002; pm = _vfitp_wls(np.vstack([C/s[:, None], [[1/sp]]]), np.r_[y/s, mu/sp], np.ones(11))[0][0]; ye = 3*np.exp(.3*x)*np.exp(.2*g.normal(size=10)); lg = _vfitp_wls(np.column_stack([np.ones(10), x]), np.log(ye))[0][1]; E = lambda x, p: p["A"]*np.exp(p["a"]*x); PE = {"A": {"init": 2.}, "a": {"init": .25}}
    csv = "T_K,value,sweep\n"+"\n".join(f"{a},{b},{c}" for c, k in (("u", t), ("v", 2*t)) for a, b in zip(x, k*x)); G = {"data": {"csv_text": csv}, "model": M}; PG = {"a": {"init": 1., "scope": "per_dataset"}}; d = {"x": x, "y": y, "sigma": s, "model": M}
    for nm, bad, good, ex, key in (("sigma", dict(parameters=P, datasets=[{"x": x, "y": y, "sigam": s, "model": M}]), dict(parameters=P, datasets=[d]), w, "sigam"), ("residual", dict(parameters=PE, datasets=[{"x": x, "y": ye, "model": E, "residual": "logg"}]), dict(parameters=PE, datasets=[{"x": x, "y": ye, "model": E, "residual": "log"}]), lg, "logg"), ("residual as a dictionary", dict(parameters=PE, datasets=[{"x": x, "y": ye, "model": E, "residual": {"mode": "log"}}]), dict(parameters=PE, datasets=[{"x": x, "y": ye, "model": E, "residual": "log"}]), lg, "residual"),
        ("priors", dict(parameters=P, datasets=[d], prior={"a": {"mean": mu, "sigma": sp}}), dict(parameters=P, datasets=[d], priors={"a": {"mean": mu, "sigma": sp}}), pm, "prior"), ("prior_sigma", dict(parameters={"a": {"init": 1., "prior_mean": mu}}, datasets=[d]), dict(parameters={"a": {"init": 1., "prior_mean": mu, "prior_sigma": sp}}, datasets=[d]), pm, "prior_"), ("group_col", dict(parameters=PG, datasets=[{**G, "group_col": "sweeep"}]), dict(parameters=PG, datasets=[{**G, "group_col": "sweep"}]), t, "sweeep")):
        res = []
        for sp_, ctl in ((good, 1), (bad, 0)):
            from equipoise.fitting import run_declarative_fit
            r, wa, why = _vfitp_try(lambda: run_declarative_fit(sp_)); v = None if r is None else r.parameters.get("a", next(iter(r.parameters.values()))); texts = [] if r is None else list(r.warnings)+wa; usual = texts if ctl else usual; told = r is None or any(key in m and m not in usual for m in texts); res.append((v, told)); ok &= (v is not None and abs(v/ex-1) < 1e-3) or (told and not ctl)
        out.append(f"{nm}: a = {res[0][0]:.4f}, wrong entry "+("refused" if res[1][0] is None else f"{res[1][0]:.4f}"+(" with a warning" if res[1][1] else ""))+f" (exact {ex:.4f})")
    return ok, "; ".join(out)

@check("V16-273", "nelder_mead_minimize in a box, convex quadratics whose minimum over the box I get from all sets of active bounds: converged = True only at the minimum, also for parameters with ranges of 10 to 1000 (K, meV, GPa) and of 1e-6 (2 % left over allowed; control: box +-1)")
def _():
    import numpy as np, itertools
    from equipoise.fitting import nelder_mead_minimize as nm
    rr = 10**float(_vfitp_rng(12).uniform(1.5, 3)); out = []; ok = True
    for h, n in ((1., 2), (100., 2), (1000., 3), (rr, 2), (1e-6, 2)):
        g = np.random.default_rng([1612, n]); bad = c = 0; N = 60 if n == 3 else 100
        for _ in range(N):
            M = g.normal(size=(n, n)); Q = M@M.T+.05*np.eye(n); m = g.uniform(-1.5, 1.5, n); f = lambda z: float((np.asarray(z)/h-m)@Q@(np.asarray(z)/h-m)); best = np.inf
            for act in itertools.product((0, -1, 1), repeat=n):
                z = np.array(act, float); F = [i for i in range(n) if act[i] == 0]; A = [i for i in range(n) if act[i]]
                if F: z[F] = m[F]-(np.linalg.solve(Q[np.ix_(F, F)], Q[np.ix_(F, A)]@(z[A]-m[A])) if A else 0)
                if abs(z).max() <= 1+1e-12: best = min(best, f(z*h))
            r = nm(f, h*g.uniform(-.9, .9, n), .3*h, bounds=(-h*np.ones(n), h*np.ones(n)), max_iter=3000, tol=1e-7*min(1., h)); c += r.converged; bad += bool(r.converged and not r.fun-best <= .01*best+1e-4)
        ok &= bad <= .02*N and c >= .5*N; out.append(f"box +-{h:.3g}, {n} variables: {c} of {N} converged, {bad} of these not at the minimum")
    return ok, "; ".join(out)

@check("V16-274", "t2g ions with strong spin-orbit coupling whose octahedra are rotated against each other: ground levels of the pair from my own diagonalisation with the spins of both sites in one frame (66 states; layered perovskite with rotated octahedra from a CIF, corundum shell 3, t2g5 and t2g1); refusal ok except for the control without rotation")
def _():
    import numpy as np
    from equipoise.single_ion import solve_single_ion as ion
    from equipoise.downfolding import downfold_two_site_exchange as f
    out = []; ok = True; ph = float(_vfitp_rng(15).uniform(3, 14))
    for nm, b, N, soc, tg, ctl in (("t2g5, tilt 0", _vfitp_perov(0.), 5, 420., 0., 1), ("t2g5, tilt 11.5 deg", _vfitp_perov(11.5), 5, 420., 0., 0), (f"t2g5, tilt {ph:.1f} deg", _vfitp_perov(ph), 5, 420., 40., 0), ("t2g5, corundum shell 3", dict(geometry="corundum_sk", shell_index=3), 5, 420., 50., 0), ("t2g1, tilt 11.5 deg", _vfitp_perov(11.5, "Os"), 1, 300., 60., 0)):
        T, R1, R2 = _vfitp_geo(b, 3); h = _vfitp_one(_vfitp_cf(3, 0., tg), soc); ex = _vfitp_lev(_vfitp_pair(N, h, h, np.kron(T, _vfitp_su2(R1, R2)), _vfitp_V(3, 2200., 250.))[:4])
        r, _, why = _vfitp_try(lambda: f(ion(dict(shell=f"t2g{N}", U=2200., J_hund=250., soc=soc, crystal_field={"trigonal": tg})), b, keep=2, strict=False)); v = None if r is None else _vfitp_lev(r.cluster_low_energies_meV)[:4]; ok &= (v is None and not ctl) or (v is not None and abs(v-ex).max() < .02*ex[-1]); out.append(f"{nm}: "+(why or _vfitp_str(v))+f" (exact {_vfitp_str(ex)})")
    return ok, "levels in meV; "+"; ".join(out)

@check("V16-275", "Cu2+ pair over a 180-degree oxygen bridge (Cu-O 1.90 A) from a CIF, apical oxygen at 2.10 to 2.80 A or missing: my own Slater-Koster hopping in the frame of the Cu-O bonds and exact diagonalisation (190 states); the apical distance does not enter the hopping; refusal ok except for the regular octahedron")
def _():
    import numpy as np
    from equipoise.single_ion import solve_single_ion as ion
    from equipoise.downfolding import downfold_two_site_exchange as f
    out = []; ok = True; rn = float(_vfitp_rng(19).uniform(2.27, 2.6)); u = (1.91/1.90)**7/4000.; T = np.zeros((5, 5)); s = np.array([3**.5/2, -.5])*1300.; T[3:, 3:] = np.outer(s, s); T[1, 1] = T[2, 2] = 650.**2; h = _vfitp_one(_vfitp_cf(5, 1300., 0., 250., 250.), 40.)
    ex = _vfitp_lev(_vfitp_pair(9, h, h, np.kron(T*u, np.eye(2)), _vfitp_V(5, 7500., 900.))[:4]); p = ion(dict(shell="d9", U=7500., J_hund=900., soc=40., crystal_field={"ten_Dq": 1300., "tetragonal": 250.}))
    for ap, rot in ((2.10, 0), (2.26, 0), (2.42, 0), (rn, 1), (None, 0)):
        c = 6.8; a = 3.8*(2**.5 if rot else 1); at = [("Cu", 0, 0, 0), ("Cu", .5, .5, 0)]+[("O", x, y, 0) for x in (.25, .75) for y in (.25, .75)] if rot else [("Cu", 0, 0, 0), ("O", .5, 0, 0), ("O", 0, .5, 0)]
        if ap: at += [("O", x, x, q*ap/c) for x in ((0, .5) if rot else (0,)) for q in (1, -1)]
        r, w, why = _vfitp_try(lambda: f(p, dict(geometry="corundum_sk", cif=_vfitp_cif(a, a, c, at), shell_index=1, center_element="Cu", V_pds_eV=-1.3, V_pdp_eV=.65, delta_pd_eV=4., V_dds_eV=0., V_ddp_eV=0., V_ddd_eV=0.), keep=2, strict=False)); v = None if r is None else _vfitp_lev(r.cluster_low_energies_meV)[:4]
        ok &= (v is None and ap != 2.10) or (v is not None and abs(v-ex).max() < .02*ex[-1]); out.append(f"apical {'none' if ap is None else f'{ap:.2f} A'}{', cell turned by 45 deg' if rot else ''}: "+(why or _vfitp_str(v, 2)))
    return ok, "levels in meV; "+"; ".join(out)+f" (exact {_vfitp_str(ex, 2)})"

@check("V16-276", "ruby pair from the downfolding: E0 of RubyPairSpec is the centre of the 32 levels (2E, 4A2) above the centre of the 16 ground levels; both centres from my own second-order calculation in one frame (Cr3+, two trigonal fields and a random one; control: no 2E splitting without spin-orbit coupling)")
def _():
    import numpy as np
    from equipoise.single_ion import solve_single_ion as ion
    from equipoise.downfolding import downfold_excited_pair_exchange as f, downfold_two_site_exchange as g
    out = []; ok = True; V = _vfitp_V(5, 4500., 750.); c = 8.065544
    for tg, soc in ((-55., 0.), (-55., 22.), (float(_vfitp_rng(18).uniform(80, 200)), 25.), (-200., 30.)):
        b = dict(geometry="corundum_sk", shell_index=2); T, R1, R2 = _vfitp_geo(b, 5); h = _vfitp_one(_vfitp_cf(5, 2150., tg), soc); W = np.kron(T, _vfitp_su2(R1, R2)); e = _vfitp_sw(3, h, h, W, V, list(range(8)), lambda i, j: (i < 4) != (j < 4)).mean(); k = _vfitp_sw(3, h, h, W, V, [0, 1, 2, 3]).mean(); ex = (e-k)*c
        p = ion(dict(shell="d3", U=4500., J_hund=750., soc=soc, crystal_field={"ten_Dq": 2150., "trigonal": tg})); s = f(p, b).to_ruby_pair_spec(g(p, b, keep={"label": "4A2"}, method="second_order_sw")); ok &= abs(s.E0_cm_inv-ex) < 1.; out.append(f"trigonal {tg:.0f} meV, spin-orbit {soc:.0f} meV: {s.E0_cm_inv:.2f} (exact {ex:.2f}; 2E splitting {s.Delta_2E_cm_inv:.1f})")
    return ok, "E0 in cm^-1; "+"; ".join(out)

@check("V16-277", "two equal ions in rotated octahedra, both in an excited multiplet: pair levels from my own calculation with the two spin axes in one frame (d1 with spin-orbit coupling, second Kramers doublet, exact 190-state diagonalisation; Cr3+ with keep = {'label': '2E'}, second order with all charge-transfer multiplets); control: shell 2, where the octahedra are not rotated")
def _():
    import numpy as np
    from equipoise.single_ion import solve_single_ion as ion, project_low_energy_multiplet as prj
    from equipoise.downfolding import downfold_two_site_exchange as f
    out = []; ok = True; tr = float(_vfitp_rng(14).uniform(60, 200)); cor = lambda s: dict(geometry="corundum_sk", shell_index=s)
    for nm, b, tg in (("shell 2", cor(2), 120.), ("shell 3", cor(3), 120.), ("shell 4", cor(4), tr), ("perovskite, 10 deg", _vfitp_perov(10.), 120.)):
        sp = dict(shell="d1", U=3500., J_hund=600., soc=180., crystal_field={"ten_Dq": 2100., "trigonal": tg}); T, R1, R2 = _vfitp_geo(b, 5); h = _vfitp_one(_vfitp_cf(5, 2100., tg), 180.); ex = _vfitp_lev(_vfitp_pair(1, h, h, np.kron(T, _vfitp_su2(R1, R2)), _vfitp_V(5, 3500., 600.), [([2, 3], [2, 3])]))
        r, _, why = _vfitp_try(lambda: f(prj(ion(sp), keep={"levels": [2, 3]}), b, strict=False)); v = None if r is None else _vfitp_lev(r.cluster_low_energies_meV)[:4]; ok &= v is not None and abs(v-ex).max() < .02*ex[-1]; out.append(f"d1, {nm}: "+(why or _vfitp_str(v))+f" (exact {_vfitp_str(ex)})")
    h = _vfitp_one(_vfitp_cf(5, 2150., -55.), 22.); V = _vfitp_V(5, 4500., 750.)
    for s in (2, 3):
        T, R1, R2 = _vfitp_geo(cor(s), 5); ex = _vfitp_lev(_vfitp_sw(3, h, h, np.kron(T, _vfitp_su2(R1, R2)), V, [4, 5, 6, 7])); r = f(ion(dict(shell="d3", U=4500., J_hund=750., soc=22., crystal_field={"ten_Dq": 2150., "trigonal": -55.})), cor(s), keep={"label": "2E"}, method="second_order_sw", strict=False); v = _vfitp_lev(r.cluster_low_energies_meV)[:16]
        ok &= abs(v-ex).max() < .02*ex[-1]; out.append(f"Cr3+ 2E, shell {s}: {_vfitp_str(v[[1, 6, 10, 15]], 2)} (exact {_vfitp_str(ex[[1, 6, 10, 15]], 2)})")
    return ok, "levels in meV; "+"; ".join(out)

@check("V16-278", "corundum pair (shells 1, 3, 4) with the second ion passed separately, once the same ion and once another one: two d1 ions with spin-orbit coupling, levels from my own exact diagonalisation (190 states), each crystal field in the frame of its own octahedron; control: shell 2 without rotation")
def _():
    import numpy as np
    from equipoise.single_ion import solve_single_ion as ion, project_low_energy_multiplet as prj
    from equipoise.downfolding import downfold_two_site_exchange as f
    out = []; ok = True; tr = float(_vfitp_rng(16).uniform(80, 200)); sp = lambda dq, t: dict(shell="d1", U=3000., J_hund=500., soc=180., crystal_field={"ten_Dq": dq, "trigonal": t}); V = _vfitp_V(5, 3000., 500.)
    for s, A, B in ((2, (2300., -100.), (2100., 160.)), (1, (2300., -100.), (2100., 160.)), (3, (2300., -100.), (2300., -100.)), (3, (2300., -100.), (2100., tr)), (4, (2200., 90.), (2200., 90.))):
        b = dict(geometry="corundum_sk", shell_index=s); T, R1, R2 = _vfitp_geo(b, 5); ex = _vfitp_lev(_vfitp_pair(1, *[_vfitp_one(_vfitp_cf(5, *q), 180.) for q in (A, B)], np.kron(T, _vfitp_su2(R1, R2)), V)[:4])
        r, _, why = _vfitp_try(lambda: f(prj(ion(sp(*A)), keep=2), b, proj2=prj(ion(sp(*B)), keep=2), strict=False)); v = None if r is None else _vfitp_lev(r.cluster_low_energies_meV)[:4]; ok &= v is not None and abs(v-ex).max() < .02*ex[-1]; out.append(f"shell {s}, {'same' if A == B else 'other'} ion: "+(why or _vfitp_str(v))+f" (exact {_vfitp_str(ex)})")
    return ok, "levels in meV; "+"; ".join(out)

@check("V16-279", "the two other routes for a pair of ions in rotated octahedra: LocalMultipletExpansion.from_fock_downfolding (d1 with spin-orbit coupling, exact diagonalisation of the pair in one frame) and downfold_excited_pair_exchange (ground times excited doublet, second order with all charge-transfer states); refusal ok except for the control, shell 2 without rotation")
def _():
    import numpy as np
    from equipoise.single_ion import solve_single_ion as ion, project_low_energy_multiplet as prj
    from equipoise.multiplet_lattice import LocalMultipletExpansion as L
    from equipoise.downfolding import downfold_excited_pair_exchange as f
    out = []; ok = True; tr = float(_vfitp_rng(17).uniform(80, 200)); sk = dict(V_pds_eV=-.9, V_pdp_eV=.45, V_dds_eV=-.15, V_ddp_eV=.08, V_ddd_eV=0.); V = _vfitp_V(5, 3000., 500.)
    for s, tg, soc in ((2, -100., 250.), (3, -100., 250.), (4, tr, 200.)):
        b = dict(geometry="corundum_sk", shell_index=s, **sk); sp = dict(shell="d1", U=3000., J_hund=500., soc=soc, crystal_field={"ten_Dq": 2300., "trigonal": tg}); T, R1, R2 = _vfitp_geo(b, 5); h = _vfitp_one(_vfitp_cf(5, 2300., tg), soc); W = np.kron(T, _vfitp_su2(R1, R2)); p = ion(sp)
        ex = _vfitp_lev(_vfitp_pair(1, h, h, W, V)[:4]); v, _, why = _vfitp_try(lambda: _vfitp_lev(np.linalg.eigvalsh(L.from_fock_downfolding(sp, keep=2, num_sites=2, bonds=[(0, 1, "b")], bond_hopping_specs={"b": b}).build_dense_hamiltonian_meV()))); ok &= s != 2 if v is None else abs(v-ex).max() < .02*ex[-1]; out.append(f"shell {s}: lattice route {why or _vfitp_str(v)} (exact {_vfitp_str(ex)})")
        ex = _vfitp_lev(_vfitp_sw(1, h, h, W, V, [0, 1, 2, 3], lambda i, j: (i < 2) != (j < 2))); v, _, why = _vfitp_try(lambda: _vfitp_lev(f(prj(p, keep={"levels": [2, 3]}), b, ground_proj=prj(p, keep=2), method="second_order_sw", strict=False).eigenvalues_rel_meV)); ok &= s != 2 if v is None else abs(v-ex).max() < .02*ex[-1]; out.append(f"excited pair {why or _vfitp_str(v[[1, 3, 7]])} (exact {_vfitp_str(ex[[1, 3, 7]])})")
    return ok, "levels in meV; "+"; ".join(out)

@check("V16-280", "octahedral bond templates: a hopping amplitude that was entered must not vanish and a bond cannot have 90 and 180 degrees at once; the matrices of the four controls are written down by hand (Rau, Lee, Kee, PRL 112, 077204 for 90 degrees; two pi orbitals for 180 degrees); refusal, or a warning that the controls do not give, ok for the contradictory entries")
def _():
    import numpy as np
    from equipoise.downfolding import build_octahedral_hopping_matrix as f
    t = float(_vfitp_rng(23).uniform(20, 90)); out = []; ok = True; usual = set(); A = np.zeros((3, 3)); A[0, 1] = A[1, 0] = t; B = np.diag([t, t, 0.]); Ax = np.zeros((3, 3)); Ax[1, 2] = Ax[2, 1] = t
    for b, ex in ((dict(geometry="edge_90", t2=t), A), (dict(geometry="edge_90", axis="x", t2=t), Ax), (dict(geometry="corner_180", t_pi=t), B), (dict(angle=180, t_pi=t), B), (dict(geometry="edge_90", t_pi=t), 0), (dict(geometry="corner_180", t2=t), 0), (dict(geometry="corner_180", t1=t, t3=-t), 0), (dict(geometry="edge_90", angle=180, t2=t), 0), (dict(geometry="edge_90", angle=172., t_pi=t), 0), (dict(geometry="corner_180", angle=95, t_pi=t), 0), (dict(angle=90, t_pi=t), 0)):
        m, w, why = _vfitp_try(lambda: np.asarray(f(b, n_orb=3)[0])); ctl = not np.isscalar(ex); usual = (_vfitp_txt(w) | usual) if ctl else usual; g = (m is not None and abs(m-ex).max() < 1e-9*t) if ctl else (m is None or bool(_vfitp_txt(w)-usual)); ok &= g; out.append(", ".join(f"{k} {v:.1f}" if isinstance(v, float) else f"{k} {v}" for k, v in b.items())+": "+("refused" if m is None else "right" if g else f"accepted, largest element {abs(m).max():.1f}"))
    return ok, "; ".join(out)

@check("V16-281", "exact_lowdin for two d8 ions with a hopping of 320 to 430 meV: gap above the nine retained levels in the certificate, and these levels, from my own diagonalisation of the full pair space; error below 0.5 % (a warning about the convergence that the control does not give is ok); control: a hopping of 60 meV")
def _():
    import numpy as np
    from equipoise.downfolding import downfold_two_site_exchange as f
    from equipoise.single_ion import solve_single_ion as ion
    q = _vfitp_rng(30); out = []; ok = True; u, j = q.uniform(5500, 7000), q.uniform(700, 900)
    for nm, U, J, tq, teg, ts, tp in (("control", 6300., 820., 1050., 0., 60., 0.), ("tetragonal, bond along y", 6300., 820., 1050., 250., 430., 0.), (f"random U {u:.0f}, J {j:.0f}", u, j, 1100., q.uniform(-200, 200), q.uniform(320, 430), q.uniform(-120, 120))):
        T = np.diag([tp, tp, 0, 0, ts])
        if "along y" in nm: a = np.array([-math.sqrt(3), -1])/2; T[3:, 3:] = ts*np.outer(a, a)
        E = _vfitp_sz0(5, 8, _vfitp_cf(5, tq, teg=teg), T, _vfitp_V(5, U, J)); E = E-E[0]; e = np.repeat(E[:3], [1, 3, 5]) if E[1]*2 < E[2] else None
        r, w, why = _vfitp_try(lambda: f(ion(dict(shell="d8", U=U, J_hund=J, soc=0., crystal_field={"ten_Dq": tq, **({"tetragonal_eg": teg} if teg else {})})), dict(matrix=T.tolist(), axis="z"), keep=3, method="exact_lowdin", strict=False))
        if r is None: ok = False; out.append(f"{nm}: {why}"); continue
        g = float(r.certificate.excitation_gap_meV); L = np.sort(r.cluster_low_energies_meV); d = abs(L-e).max() if e is not None else np.nan; W = {t for t in _vfitp_txt(list(r.certificate.warnings)+w) if "onverge" in t}; usual = W if nm == "control" else usual; told = bool(W-usual); ok &= bool((abs(g/(E[3]-E[2])-1) < .005 and d < .005*E[2]) or told); out.append(f"{nm}, hopping {ts:.0f}: gap {g:.2f} (exact {E[3]-E[2]:.2f}), highest retained level {L[-1]:.3f} (exact {E[2]:.3f}) meV")
    return ok, "; ".join(out)

@check("V16-282", "NMR and ODMR of a chain in a magnetic field: internal field = hyperfine constant (or the field of a point dipole on its axis, 2 mu0 m/(4 pi r^3), r = 3.2 A) times my own chain moment (exact diagonalisation with the g, D and J of the earlier stages as input); spin-1 chains and a spin-1/2 chain solved by MPS; if the moment is not known: a warning about the moment (one that the control does not give) or a refusal ok; control: spin-1/2 chain solved exactly")
def _():
    import numpy as np
    out = []; ok = True; Bz = float(_vfitp_rng(20).uniform(10, 18)); ni = dict(_VFITP_NI, crystal_field={"ten_Dq": 1100., "tetragonal": -250.}); ir = dict(_VFITP_IR, crystal_field={"tetragonal": -120.})
    for nm, ion, keep, b, lat, B, A in (("spin 1/2, 5 sites, exact", ir, 2, dict(geometry="corner_180", axis="y", t_pi=22.), dict(family="heisenberg_xyz_chain", n_sites=5, solver="ed"), 9., 4.), ("spin 1/2, 6 sites, MPS", ir, 2, dict(geometry="corner_180", axis="y", t_pi=22.), dict(family="heisenberg_xyz_chain", n_sites=6, solver="mps"), 9., 4.), ("spin 1, 4 sites", ni, 3, dict(geometry="corner_180", axis="z", t_sigma=70.), dict(family="spin1_haldane_chain", n_sites=4), 15., -8.), ("spin 1, 3 sites", ni, 3, dict(geometry="corner_180", axis="z", t_sigma=60.), dict(family="spin1_haldane_chain", n_sites=3), Bz, 5.),
        ("ODMR, spin 1/2, 5 sites, exact", ir, 2, dict(geometry="corner_180", axis="y", t_pi=22.), dict(family="heisenberg_xyz_chain", n_sites=5, solver="ed"), 9., None), ("ODMR, spin 1, 3 sites", ni, 3, dict(geometry="corner_180", axis="z", t_sigma=60.), dict(family="spin1_haldane_chain", n_sites=3), 15., None)):
        r, w, why = _vfitp_pipe(ion, keep, {"b": b}, dict(lat, boundary="open", B_cubic_T=[0, 0, B]), dict(quantities=["nmr"], nmr=dict(isotope="61Ni", hyperfine_T_per_muB=A, b_ext_T=[0, 0, B])) if A else dict(quantities=["odmr"], odmr=dict(dipole_displacement_angstrom=[0, 0, 3.2]))); key, sub = ("b_int_T", "nmr") if A else ("b_stray_int_T", "odmr"); A = A or 2*.92740101/3.2**3
        if r is None: ok &= "exact" not in nm; out.append(f"{nm}: refused"); continue
        od = r.projection.operator_dictionary; x = r.exchange_bonds["b"]
        if keep == 2: g = np.asarray(od.g_tensor_signed); m = -g@_vfitp_chain(.5, [(np.asarray(x.exchange_tensor_meV), 0.)]*(lat["n_sites"]-1), -B*g[2])[1]
        else: g = np.asarray(od.g_tensor); s = _vfitp_spin(1.); J = x.J_spin1_haldane_meV; m = g@_vfitp_chain(1., [(J*np.eye(3), J*x.beta_bq)]*(lat["n_sites"]-1), B*g[2], od.zfs_D_meV*s[2]@s[2])[1]
        v = r.observations[sub].get(key); v = None if v is None else float(np.asarray(v)[2]); W = {t for t in _vfitp_txt(list(r.warnings)+w) if "moment" in t.lower()}; usual = W if "exact" in nm else usual; told = bool(W-usual); good = v is not None and abs(v-A*m[2]) < .05*abs(A*m[2]); ok &= good or (told and "exact" not in nm); out.append(f"{nm}, {B:.1f} T: internal field {v} T"+(" with a warning" if told else "")+f" (exact {A*m[2]:.4g})")
    return ok, "; ".join(out)

@check("V16-283", "pipeline entries that no stage reads (misspelled keys in project, exchange, observe, the crystal field, corundum and Wannier bonds; a field given as B_T; a cell vector missing from the Wannier file) must be refused or named in a warning, or act like the right spelling; control: the right spelling of each runs and changes the result")
def _():
    import numpy as np
    from equipoise.downfolding import run_downfolding_pipeline as run, build_octahedral_hopping_matrix as hop
    from equipoise.abinitio import WannierTightBinding as W
    t = float(_vfitp_rng(21).uniform(15, 30)); b0 = dict(geometry="corner_180", axis="x", t_pi=t); L = dict(family="heisenberg_xyz_chain", n_sites=4); M = dict(family="multilevel_cef", n_sites=2, d_keep=2); q = dict(temperatures_K=[4.], quantities=["chi_T"]); h = np.zeros((3, 6, 6)); a = np.array([[12., 40, 5], [40, 12, 5], [5, 5, -35]]); h[2, :3, 3:] = -a; h[1, :3, 3:] = -.2*a; h[0] = h[2].T; h[1] += h[1].T; tb = W(6, np.array([[0, -1, 0], [0, 0, 0], [0, 1, 0]]), np.ones(3, int), h, [0, 0, 0, 1, 1, 1], list("abcdef"))
    def go(ion={}, pro={"keep": 2}, ex={}, lat=None, obs=None, f=None): return lambda: f(run([dict(stage="single_ion", **_VFITP_IR, **ion), dict(stage="project", **pro), dict(stage="exchange", bonds={"b": b0}, **ex)]+([dict(stage="lattice", **lat)] if lat else [])+([dict(stage="observe", **obs)] if obs else []), strict=False))
    lev = lambda r: (r.single_ion.energies_meV[2]-r.single_ion.energies_meV[0], r.warnings); dim = lambda r: (r.projection.certificate.target_dim, r.warnings); met = lambda r: (r.exchange_bonds["b"].method_used == "exact_lowdin", r.warnings); tem = lambda r: (np.ravel(r.observations["thermodynamics"]["temperatures_K"])[0], r.warnings); mag = lambda r: (np.ravel(r.thermo_result.magnetization_per_site_muB)[2], r.warnings); wa = lambda **k: lambda: (hop(dict(wannier_tb=tb, site_u=0, site_v=1, **k), n_orb=3)[0][0, 1].real, []); co = lambda **k: lambda: (np.linalg.norm(hop(dict(geometry="corundum_sk", **{**dict(shell_index=2), **k}), n_orb=3)[0]), [])
    c4 = dict(keep=4); out = []; ok = True
    for nm, key, bad, good, plain in (("project", "keap", go(pro=dict(keap=4), f=dim), go(pro=c4, f=dim), go(f=dim)), ("exchange", "methd", go(ex=dict(methd="second_order_sw"), f=met), go(ex=dict(method="second_order_sw"), f=met), go(f=met)), ("observe", "temperatures_k", go(lat=L, obs=dict(temperatures_k=[7.], quantities=["chi_T"]), f=tem), go(lat=L, obs=dict(q, temperatures_K=[7.]), f=tem), go(lat=L, obs=dict(quantities=["chi_T"]), f=tem)), ("crystal field", "tetragnal", go(ion=dict(crystal_field={"tetragnal": 200.}), f=lev), go(ion=dict(crystal_field={"tetragonal": 200.}), f=lev), go(f=lev)),
        ("multilevel lattice", "B_T", go(lat=dict(M, B_T=[0, 0, 8.]), obs=q, f=mag), go(lat=dict(M, B_cubic_T=[0, 0, 8.]), obs=q, f=mag), go(lat=M, obs=q, f=mag)), ("corundum bond", "V_pds", co(V_pds=-3.), co(V_pds_eV=-3.), co()), ("corundum bond", "pressure", co(pressure=20.), co(pressure_GPa=20.), co()), ("Wannier bond", "r", wa(r=(0, 1, 0)), wa(R=(0, 1, 0)), wa()), ("Wannier bond", "R = (0, 2, 0), absent", wa(R=(0, 2, 0)), wa(R=(0, 1, 0)), wa())):
        g = good()[0]; p = plain()[0]; ctl = abs(g-p) > 1e-3*max(1., abs(g)); r, w, why = _vfitp_try(bad); told = r is None or any(re.search(r"(?<!\w)"+key.split()[0]+r"(?!\w)", str(m)) for m in list(r[1])+w); v = None if r is None else float(r[0]); fine = told or (abs(v-g) < 1e-6*abs(g) and "absent" not in key); ok &= bool(ctl and fine); out.append(f"{nm}, {key}: "+("refused" if v is None else "named in a warning" if told else f"{v:.4g} (right spelling {g:.4g}, without the entry {p:.4g})" if "absent" not in key else f"hopping {v:.4g} without a word"))
    return ok, "; ".join(out)

@check("V16-284", "lattice stage for chains: ground energy and gap of the chain with the couplings of the earlier stages, from my own exact diagonalisation (spin 1 in a field of 8 T with trigonal D along [111], full exchange tensor with Gamma, two different bonds in turn); for two bonds also their mean, if a warning says so; a warning with the numbers of another model is not enough, refusal ok; controls, not to be refused: tetragonal D, Heisenberg bond")
def _():
    import numpy as np
    out = []; ok = True; e9 = dict(geometry="edge_90", axis="z", t1=15., t2=40., t3=-50.); tx = float(_vfitp_rng(22).uniform(50, 80)); ex_ = dict(geometry="edge_90", axis="x", t1=-10., t2=tx, t3=20.); c1 = dict(geometry="corner_180", axis="x", t_pi=22.); s = _vfitp_spin(1.); cz = dict(geometry="corner_180", axis="z", t_sigma=70.)
    ni = lambda k, v: dict(_VFITP_NI, crystal_field={"ten_Dq": 1100., k: v}); n3 = np.ones(3)/3**.5
    for nm, ion, bonds, L, n in (("tetragonal D", ni("tetragonal", -250.), {"b": cz}, 4, np.eye(3)[2]), ("trigonal D", ni("trigonal", -300.), {"b": cz}, 4, n3), ("trigonal D, other sign", ni("trigonal", 200.), {"b": cz}, 3, n3), ("Heisenberg", _VFITP_IR, {"b": c1}, 6, None), ("Gamma, z bond", _VFITP_IR, {"b": e9}, 6, None), ("Gamma, x bond", _VFITP_IR, {"b": ex_}, 5, None), ("two bonds", _VFITP_IR, {"b": c1, "c": dict(c1, t_pi=40.)}, 4, None), ("two bonds, other order", _VFITP_IR, {"b": dict(c1, t_pi=40.), "c": c1}, 4, None)):
        Bz = 0. if n is None else 8.; r, w, why = _vfitp_pipe(ion, 2 if n is None else 3, bonds, dict(family="heisenberg_xyz_chain" if n is None else "spin1_haldane_chain", n_sites=L, boundary="open", B_cubic_T=[0, 0, Bz]))
        if r is None: ok &= nm not in ("tetragonal D", "Heisenberg"); out.append(f"{nm}: {why}"); continue
        x = list(r.exchange_bonds.values()); gB = Bz*np.asarray(r.projection.operator_dictionary.g_tensor)[2]; J = [(np.asarray(q.exchange_tensor_meV), 0.) if n is None else (q.J_spin1_haldane_meV*np.eye(3), q.J_spin1_haldane_meV*q.beta_bq) for q in x]; D = None
        if n is not None: sn = sum(n[a]*s[a] for a in range(3)); D = r.projection.operator_dictionary.zfs_D_meV*sn@sn
        e = [_vfitp_chain(.5 if n is None else 1., [J[i % len(J)] for i in range(L-1)], gB, D)[0]]; o = r.experimental_observables; v = (o["ground_energy_meV"], o["gap_meV"])
        if len(J) > 1 and any("averag" in str(m) or "mean" in str(m) for m in list(r.warnings)+w): e.append(_vfitp_chain(.5, [((J[0][0]+J[1][0])/2, 0.)]*(L-1), [0]*3)[0])
        good = any(abs(v[0]-q[0]) < 2e-3*abs(q[0]) and v[1] is not None and abs(v[1]-(q[1]-q[0])) < 2e-3*abs(q[0]) for q in e); ok &= good; out.append(f"{nm}: E {v[0]:.4f}, gap {v[1]:.4f} (exact {e[0][0]:.4f}, {e[0][1]-e[0][0]:.4f}"+(f"; with the mean bond {e[1][0]:.4f}, {e[1][1]-e[1][0]:.4f}" if len(e) > 1 else "")+")")
    return ok, "meV; "+"; ".join(out)

@check("V16-285", "average_over_distributions of a Gaussian line that is 100 times narrower than the Gaussian spread: analytic mean; converged = True only if the line part is right within 20 % (sigma and sigma_rel, 1 % background, peak height 1e-9, two distributions); a smooth function must be certified and cost the same in every unit (lognormal given by its median, moment known in closed form)")
def _():
    import numpy as np
    from equipoise.distribution_average import average_over_distributions as avg
    q = _vfitp_rng(13); out = []; ok = True; w = .01; e = lambda t: math.exp(-.5*t*t) if abs(t) < 38 else 0.; S = math.hypot(1, w); two = {"g": {"kind": "gaussian", "mean": 2., "sigma": .1}}
    for nm, mu, s, key, amp, bg, extra, N in (("sigma", 7., .5, "sigma", 1., 0., {}, 40), ("sigma_rel", 7., .5, "sigma_rel", 1., 0., {}, 40), ("background 1 %", -3., .2, "sigma", 1., .01, {}, 40), ("height 1e-9", 7., .5, "sigma", 1e-9, 0., {}, 40), ("two distributions", 1., .1, "sigma", 1., 0., two, 6)):
        c = b = 0
        for z in q.uniform(-1.5, 1.5, N):
            x0 = mu+s*z; r = avg(lambda p: bg+amp*e((p["B"]-x0)/(w*s))*(1+.5*(p.get("g", 2.)-2.)), {"B": {"kind": "gaussian", "mean": mu, key: s/(abs(mu) if key == "sigma_rel" else 1.)}, **extra}, warn=False); ex = amp*w/S*e(z/S); c += r.converged; b += bool(r.converged and not abs(float(r.mean)-bg-ex) < .2*ex)
        ok &= b == 0; out.append(f"{nm}: {c} of {N} certified, {b} of these wrong")
    n = []; m = []
    for u in (1., 1e-6, 3e-7):
        r = avg(lambda p: u*(150/p["J"])**3, {"J": {"kind": "lognormal", "median": 150., "sigma_log": .4}}, warn=False); n.append(r.n_evaluations); ok &= r.converged and abs(float(r.mean)/u/math.exp(.72)-1) < 1e-3
        t = avg(lambda p: u*(1+.1*p["B"]), {"B": {"kind": "gaussian", "mean": 3., "sigma": .2}}, warn=False); m.append(t.n_evaluations); ok &= t.converged and abs(float(t.mean)/u/1.3-1) < 1e-3
    ok &= max(n) <= 2*min(n) and max(m) <= 2*min(m); return ok, "; ".join(out)+f"; smooth functions in the units 1, 1e-6, 3e-7: {n} evaluations, last one converged {r.converged}, and {m}"

@check("V16-286", "average_over_distributions with a misspelled parameter name: the function never sees the distribution, so the result is the value without any spread; refused, a warning, or converged = False ok; control: the right names give the analytic mean of B^2 and of B^2 J without a warning")
def _():
    q = _vfitp_rng(31); from equipoise.distribution_average import average_over_distributions as avg
    b, s, j, t = q.uniform(5, 30), q.uniform(1, 4), q.uniform(1, 3), .2; G = lambda m, w: {"kind": "gaussian", "mean": m, "sigma": w}; base = {"field": b, "J": j}; one = lambda p: p["field"]**2; two = lambda p: p["field"]**2*p["J"]**2; out = []; ok = True
    for nm, f, d, ex in (("feild", one, {"feild": G(b, s)}, None), ("field", one, {"field": G(b, s)}, b*b+s*s), ("field and j", two, {"field": G(b, s), "j": G(j, t)}, None), ("field and J", two, {"field": G(b, s), "J": G(j, t)}, (b*b+s*s)*(j*j+t*t))):
        r, w, why = _vfitp_try(lambda: avg(f, d, base_params=base)); right = (b*b+s*s)*((j*j+t*t) if "and" in nm else 1); told = r is None or bool(w) or not r.converged
        if ex is None: ok &= told; out.append(f"{nm}: "+("refused" if r is None else f"{float(r.mean):.3f}, "+("reported" if told else "converged True, no warning")+f" (with the spread {right:.3f})"))
        else: ok &= bool(r is not None and not told and abs(float(r.mean)/ex-1) < 1e-3); out.append(f"{nm}: "+(why if r is None else f"{float(r.mean):.3f} (exact {ex:.3f})"))
    return ok, "; ".join(out)

# ==================== V16-287 to V16-292: ruby pairs, lines with a change of the total spin

_vruby_KB, _vruby_MUB = .695034800, .466864478   # 1/cm per K, 1/cm per T

_vruby_P3 = dict(J_cm_inv=11.6, j_cm_inv=.12, D1_cm_inv=-.19, E0_cm_inv=14257.21, Delta_2E_cm_inv=29., J_a_cm_inv=-53.97, J_c_cm_inv=-6.27, V_res_cm_inv=7.01, V_res_x_cm_inv=-28.48, Dg_exc_cm_inv=-.19)

_vruby_P4 = dict(J_cm_inv=-6.95, j_cm_inv=.1, D1_cm_inv=-.19, E0_cm_inv=14398.99, Delta_2E_cm_inv=29., J_a_cm_inv=27.99, J_c_cm_inv=-58.49, V_res_cm_inv=55.56, V_res_x_cm_inv=33.65, Dg_exc_cm_inv=-.19)

def _vruby_rng(k): return np.random.default_rng([int(os.environ.get("AUDIT_SEED", "16")), k])

def _vruby_try(f):
    """(result or None, readable reason): a missing field, key or function fails the check, it does not stop it"""
    try: return f(), ""
    except Exception as e: t = str(e); return None, "no field single_ion_strength" if "single_ion_strength" in t and ("unexpected" in t or "Unknown" in t) else f"no key {t}" if isinstance(e, KeyError) and len(t) < 40 else f"{type(e).__name__} ({t[:75]})"

def _vruby_draw(rng, J=None, D=True):
    """random pair of the kind of the third and fourth neighbours (1/cm), time reversal respected (no tau_z in exchange and transfer)"""
    u = lambda a, b: round(float(rng.uniform(a, b)), 2); d = -u(.1, .3) if D else 0.
    return dict(J_cm_inv=J or u(6, 13)*(1 if rng.random() < .5 else -1), j_cm_inv=-9.7 if J == 83.6 else u(-.2, .2), D1_cm_inv=d, E0_cm_inv=u(14200, 14400), Delta_2E_cm_inv=u(20, 38) if D else 0., J_a_cm_inv=u(-60, 60), J_c_cm_inv=u(-60, 60), V_res_cm_inv=u(-60, 60), V_res_x_cm_inv=u(-60, 60), Dg_exc_cm_inv=d)

def _vruby_own(p, w=(1., 1.), B=0., two=True, ge=1.98, gg=1.984, go=.46):
    """own pair in a field B (number: along c; or three components, T): ground energies and total spins, excited energies and exciton parities (+1, -1; 0: one ion only), strengths [ground, excited] of the exchange-induced part and of the single-ion part (R = 1).
    V_q: spin tensor of rank 1 from spin 1/2 to 3/2, <3/2 M|V_q|1/2 m> = CG(1/2 m; 1 q|3/2 M) = [C(2, q+1)/C(3, M+3/2)]^(1/2). Exchange part V.S(partner), single-ion part V_q of the excited ion.
    The transition on the other ion is the same one with the ions swapped (P); for exciton parity e the weight w[0] goes with the final states of swap parity e, w[1] with -e"""
    k = np.kron; b = (0., 0., B) if np.isscalar(B) else B
    def sp(s): m = np.arange(s, -s-.1, -1); u = np.diag(np.sqrt(s*(s+1)-m[1:]*(m[1:]+1)), 1); return [(u+u.T)/2+0j, (u-u.T)/2j, np.diag(m)+0j]
    G, E, I2, I4 = sp(1.5), sp(.5), np.eye(2), np.eye(4); D = G[2]@G[2]-1.25*I4; T = lambda a, b, c: k(k(a, b), c); P = np.eye(16).reshape(4, 4, 16).transpose(1, 0, 2).reshape(16, 16)
    x = sum(k(a, a) for a in G); eg, vg = np.linalg.eigh(p["J_cm_inv"]*x+p["j_cm_inv"]*x@x+p["D1_cm_inv"]*(k(D, I4)+k(I4, D))+_vruby_MUB*gg*sum(c*(k(a, I4)+k(I4, a)) for c, a in zip(b, G)))
    S = np.rint(np.sqrt(np.real(np.einsum("in,ij,jn->n", vg.conj(), 2*x+7.5*np.eye(16), vg))+.25)-.5).astype(int)
    y = sum(T(I2, a, b) for a, b in zip(E, G)); tx, one = T(E[0], I2, I4), np.eye(16)
    h = p["E0_cm_inv"]*one+2*p["Delta_2E_cm_inv"]*T(E[2], E[2], I4)+(p["J_a_cm_inv"]*one+p["J_c_cm_inv"]*tx)@y+p["Dg_exc_cm_inv"]*T(I2, I2, D)+_vruby_MUB*(sum(c*(ge*T(I2, a, I4)+gg*T(I2, I2, g)) for c, a, g in zip(b, E, G))+2*go*b[2]*T(E[2], I2, I4))
    V = {q: np.array([[math.sqrt(math.comb(2, q+1)/math.comb(3, i)) if q == 1-i+j else 0. for j in range(2)] for i in range(4)]) for q in (-1, 0, 1)}; up = G[0]+1j*G[1]; Sq = {1: -up/2**.5, 0: G[2], -1: up.conj().T/2**.5}
    X = [k(t[None], sum((-1)**q*k(V[q], Sq[-q]) for q in V)) for t in I2]; N = [k(t[None], k(V[q], I4)) for t in I2 for q in V]; ee, pr, W = [], [], [[], []]
    for e in ((1, -1) if two else (0,)):
        a, v = np.linalg.eigh(h+e*(p["V_res_cm_inv"]*one+p["V_res_x_cm_inv"]*tx)); ee.append(a); pr += [e]*16
        for l, O in zip(W, (X, N)): l.append(sum(f*abs(vg.conj().T@Q@o@v)**2 for o in O for f, Q in (((w[0], (one+e*P)/2), (w[1], (one-e*P)/2)) if two else ((1., one),))))
    ee = np.concatenate(ee); o = np.argsort(ee, kind="stable"); return eg, S, ee[o], np.array(pr)[o], *(np.hstack(l)[:, o] for l in W)

# limits of the checks below: 3e-4 of the total strength (n_transitions drops lines below 1e-6), 0.01 1/cm for energies (fine structure of the lines: 0.2 to 6 1/cm)

def _vruby_int(own, R, T):
    """total strengths W = exchange part + 1.25 R single-ion part, emission and absorption of all [ground, excited] pairs at the temperature T"""
    eg, S, ee, pr, WT, WS = own; W = WT+1.25*R*WS; b = lambda e: (lambda x: x/x.sum())(np.exp(-(e-e[0])/_vruby_KB/T)); return W, W*b(ee), W*b(eg)[:, None]

def _vruby_model(nm, p, R=0., preset=False, **kw):
    """package model with the single-ion strength R (a control with R = 0 also runs without this field). preset: only the levels p are replaced, the dipole weights stay, with R = None also the strength"""
    from equipoise import ruby_pair as rp
    kw = {**p, **kw, **({"single_ion_strength": R} if R or R == 0 and "single_ion_strength" in rp.RubyPairSpec.__dataclass_fields__ else {})}; return rp.RubyPairModel(rp.RubyPairRegistry.get_spec(nm, **kw) if preset else rp.RubyPairSpec(pair_type=nm, **kw))

def _vruby_top(own, R, T, s=None, low=False):
    """energies of the brightest line, or of the brightest one to total spin s (all within 1 % if two are equal); low: line of the lowest excited level with the largest strength"""
    W, em, _ab = _vruby_int(own, R, T); m = own[1] == s if s is not None else own[1] >= 0; e = (own[2]-own[0][m][:, None])[:, :1 if low else 32].ravel(); I = (W if low else em)[m][:, :1 if low else 32].ravel(); o = np.argsort(e); g = np.cumsum(np.r_[0, np.diff(e[o]) > 1e-4]); y = np.bincount(g, I[o]); return (np.bincount(g, e[o])/np.bincount(g))[y > .99*y.max()]

@check("V16-287", "second neighbours in ruby, Kisliuk, Chang, Scott and Pryce, Phys. Rev. 184, 367 (1969), Table III: at 4 K two emission lines, 7452 A to S = 3 and 7214 A to S = 1, from one upper level (each at least 2 % of the total, all the rest below 2 %; their ratio is not checked); absorption lines "
       "7092 A and 6994 A present at 4 K, both from S = 0; ground levels J x + j x^2. The excited parameters may be chosen on this table, so this is a check of the inputs and of the selection rule. Control, Table I: strongest line N1 7041 A to S = 2, N2 7009 A to S = 1, nothing to S = 0 or 3")
def _():
    from equipoise import ruby_pair as rp
    out = []; ok = True; T = 4.2; lam = lambda d: d["wavelength_nm"]; Eg = lambda s: 83.6*(x := s*(s+1)/2-3.75)-9.7*x*x   # ref: Kisliuk 1969, J and j of the second neighbours
    for nm, line, s in (("3nn", 704.1, 2), ("4nn", 700.9, 1)):   # ref: Kisliuk 1969, Table I
        L = rp.RubyPairModel(nm).n_transitions(temperature_K=T); t = sum(d["emission_intensity"] for d in L); m = max(L, key=lambda d: d["emission_intensity"]); far = sum(d["emission_intensity"] for d in L if d["ground_S"] in (0, 3))/t
        good = abs(lam(m)-line) < .15 and m["ground_S"] == s and far < 1e-3; ok &= good; out.append(f"control {nm} "+("ok" if good else "WRONG")+f": {lam(m):.2f} nm to S = {m['ground_S']}, share to S = 0 and 3 {far:.1e}")
    L = rp.RubyPairModel("2nn").n_transitions(temperature_K=T)
    for key, want, rest in (("emission_intensity", ((745.2, 3), (721.4, 1)), .02), ("absorption_intensity", ((709.2, 0), (699.4, 0)), 1.)):   # ref: Kisliuk 1969, Table III
        # calibrated: the excited parameters of the preset may be chosen on this table. Limit 0.13 nm: 1 A of the table and the fine structure of a line, up to 1.5 1/cm
        t = sum(d[key] for d in L) or 1.; I = [sum(d[key] for d in L if abs(lam(d)-l) < .13 and d["ground_S"] == s)/t for l, s in want]; up = [sum(d[key]*(d["energy_cm_inv"]+Eg(s)-Eg(0)) for d in L if abs(lam(d)-l) < .13 and d["ground_S"] == s)/t/max(i, 1e-30) for (l, s), i in zip(want, I)]
        ok &= min(I) > .02 and 1-sum(I) < rest and (rest == 1 or abs(up[0]-up[1]) < 3); other = {}
        for d in L:
            if d[key] > .02*t and not any(abs(lam(d)-l) < .13 and d["ground_S"] == s for l, s in want): other[f"{lam(d):.1f} (S {d['ground_S']})"] = d[key]/t
        out.append(f"2nn {key[:-10]}: "+", ".join(f"{l} nm (S {s}) {i:.3f}" for (l, s), i in zip(want, I))+f", all the rest {1-sum(I):.3f}"+(f" with {', '.join(f'{k} {v:.2f}' for k, v in other.items())}" if other else "")+(f", upper levels {up[0]:.1f} and {up[1]:.1f} 1/cm" if min(I) > 0 else ""))
    return ok, "; ".join(out)

@check("V16-288", "parity rule of a pair with an inversion centre (second neighbours): the electric dipole operator is odd under the swap of the two ions, so a level of exciton parity -1 (antisym) emits only to S = 3, 1 and one of parity +1 (sym) only to S = 2, 0; intensities of my own pair Hamiltonian and "
       "operators for random excited parameters that respect time reversal, strength R of the single-ion part 0 and above; the presets of the other pairs have no inversion centre and no single-ion part (R = 0), their levels are replaced as well; control: pair without inversion centre, each parity emits to both kinds")
def _():
    rng = _vruby_rng(287); out = []; ok = True; r = [round(float(rng.uniform(.2, 5)), 2) for _ in range(3)]
    for nm, tag, R, w in (("4nn", "control, no centre, R = 0", 0., (1, 1)), ("2nn", "2nn, R = 0", 0., (0, 2)), ("2nn", f"2nn, R = {r[0]}", r[0], (0, 2)), ("2nn", f"2nn, R = {r[1]}", r[1], (0, 2)), ("4nn", f"no centre, R = {r[2]}", r[2], (1, 1)), *((x, f"control, preset {x}", None, (1, 1)) for x in ("1nn", "3nn", "4nn"))):
        pre = nm == "2nn" or R is None; p = _vruby_draw(rng, 83.6 if nm == "2nn" else None); T = round(float(rng.uniform(60, 300)), 1); own = _vruby_own(p, w); em = _vruby_int(own, R or 0., T)[1]; ex = {(b, s): em[own[1] == s][:, own[3] == e].sum() for b, e in (("sym", 1), ("antisym", -1)) for s in range(4)}
        L, why = _vruby_try(lambda: _vruby_model(nm, p, R, pre, **({"J_b_cm_inv": 0., "V_res_z_cm_inv": 0., "Jz_exc_cm_inv": 0.} if pre else {})).n_transitions(temperature_K=T))
        if L is None: ok = False; out.append(f"{tag}: {why}"); continue
        x = {k: sum(d["emission_intensity"] for d in L if (d["exciton_branch"], d["ground_S"]) == k) for k in ex}; t = sum(ex.values()); bad = [k for k in ex if not abs(x[k]-ex[k]) < 3e-4*t]; no = sum(x[b, s] for b, s in x if (s % 2 == 1) == (b == "sym"))/sum(x.values()); ok &= not bad and (nm != "2nn" or no < 1e-6)
        out.append(f"{tag}, {T} K: "+("ok" if not bad else "WRONG "+", ".join(f"{b} to S = {s} {x[b, s]:.4f} (exact {ex[b, s]:.4f})" for b, s in bad))+f", share against the rule {no:.1e}")
    return ok, "; ".join(out)

@check("V16-289", "emission and absorption of a pair without inversion centre, summed for each total spin of the ground level, at two temperatures: W = exchange part + 1.25 R x single-ion part from my own operators, random pairs with random weights w1, w2 of the two dipole operators, also in a tilted field and for a single excited ion (no weights there); the sum of all strengths is "
       "40 (w1 + w2) (1 + R), or 40 (1 + R) for a single excited ion; the lines carry it as transition_weight, its parts as single_ion_weight and delta_s0_weight; control: R = 0")
def _():
    rng = _vruby_rng(288); out = []; ok = True; u = lambda a, b: round(float(rng.uniform(a, b)), 2); O = (0., 0., 0.); F = lambda: (u(2, 6), u(2, 6), u(2, 6))   # in a tilted field one line has all three components q
    for nm, R, B, two in (("control", 0., O, True), ("control, field", 0., F(), True), ("control, one ion", 0., F(), False), ("two ions", u(.2, 1), O, True), ("two ions", u(1, 6), O, True), ("two ions, field", u(.3, 4), F(), True), ("one ion", u(.3, 4), O, False), ("one ion, field", u(.3, 4), F(), False)):
        p = _vruby_draw(rng); w = (u(.2, 1.8), u(.2, 1.8)); own = _vruby_own(p, w, B, two); tag = f"{nm}, R = {R}, w = {w}"+(f", {B} T" if any(B) else ""); n = 40*sum(w) if two else 40; Ts = (u(6, 25), u(80, 250))
        def run():
            m = _vruby_model("4nn", p, R, b_ext_T=B, homonuclear_resonance=two, dipole_weight_sym=w[0], dipole_weight_antisym=w[1]); res = []
            for T in Ts:
                L = m.n_transitions(temperature_K=T, min_weight=1e-12); _w, em, ab = _vruby_int(own, R, T)
                for k, M in (("emission", em), ("absorption", ab)): res.append((k, T, np.array([sum(d[k+"_intensity"] for d in L if d["ground_S"] == s) for s in range(4)]), np.array([M[own[1] == s].sum() for s in range(4)])))
            sol = m.solve(); tot = {} if not R else {**{f"sum of {k}": (sol[k].sum(), v) for k, v in (("transition_weight_matrix", n*(1+R)), ("single_ion_weight_matrix", n*R)) if k in sol}, **{f"sum of the line key {k}": (sum(d[k] for d in L), v) for k, v in (("transition_weight", n*(1+R)), ("single_ion_weight", n*R), ("delta_s0_weight", n))}}
            return res, tot
        r, why = _vruby_try(run)
        if r is None: ok = False; out.append(f"{tag}: {why}"); continue
        msg = [f"{k} at {T} K to S = 0..3 {x.round(4)} (exact {e.round(4)})" for k, T, x, e in r[0] if not np.abs(x-e).max() < 3e-4*e.sum()]+[f"{k} {x:.3f} (exact {e:.3f})" for k, (x, e) in r[1].items() if not abs(x/e-1) < 3e-4]
        ok &= not msg; out.append(f"{tag}: "+("ok" if not msg else f"WRONG in {len(msg)} values, "+msg[0]))
    return ok, "; ".join(out)

@check("V16-290", "quantities derived from the line strengths follow the total strength: mean energy of grouped lines, share of the lines from the lowest emitting level and its table, export to the rate engine, emission centroid, and the labels N(S=0) to N(S=3) of predict_for_fit (brightest line to that total spin at 4.2 K; "
       "with exc:lowest the strongest line of the lowest level) against my own levels and operators, also for a lowest level without any exchange strength (pure S* = 2, parity -1, inversion centre); control: R = 0")
def _():
    rng = _vruby_rng(289); out = []; ok = True; u = lambda a, b: round(float(rng.uniform(a, b)), 2)
    def draw(dark):   # J > 0, one parity in the group of levels below a gap; dark: the lowest five states have no exchange strength
        while True:
            p = _vruby_draw(rng, u(6, 13), not dark); o = _vruby_own(p, (0, 2) if dark else (1, 1)); a = o[2]-o[2][0]; n = int(np.sum(a < 7))
            if 25 < a[n] < 90 and a[n-1] < 5 and abs(o[3][:n].sum()) == n and (not dark or (n == 5 and o[4][:, :5].sum() < 1e-12)): return p, n
    for nm, R, w, p, n in (("control", 0., (1, 1), *draw(False)), ("third neighbours", u(.5, 3), (1, 1), _vruby_P3, 5), ("random", u(.5, 5), (1, 1), *draw(False)), ("dark lowest level", u(.3, 3), (0, 2), *draw(True))):
        own = _vruby_own(p, w); eg, S, ee, *_x = own; T = u(60, 200); W, em, _ab = _vruby_int(own, R, T); m, why = _vruby_try(lambda: _vruby_model("3nn", p, R, dipole_weight_sym=float(w[0]), dipole_weight_antisym=float(w[1]))); tag = f"{nm}, R = {R}"
        if m is None: ok = False; out.append(f"{tag}: {why}"); continue
        gap = (ee[n-1]+ee[n])/2-ee[0]; share = em[:, :n].sum()/em.sum(); E = ee-eg[:, None]; key = "transition_weight" if R else "delta_s0_weight"; res = []; ss = (3, 1) if w[0] == 0 else (0, 1, 2, 3) if R else (1, 2)
        def mean(s):   # mean energy of the lines from the lowest n levels to total spin s, grouped within 3 1/cm
            L = [d for d in m.n_transitions(temperature_K=T, group_tol_cm_inv=3.) if d["ground_S"] == s and d["energy_cm_inv"] < ee[0]+gap-eg[S == s].mean()]; return sum(d[key]*d["energy_cm_inv"] for d in L)/sum(d[key] for d in L)
        def near(label, *a): x = float(m.predict_for_fit(None, {}, labels=[label])[0]); return min(_vruby_top(own, R, 4.2, *a), key=lambda e: abs(e-x)), x
        def table(s): L = m.excited_zpl_transition_table(temperature_K=T, window_cm_inv=gap); return sum(d["emission_intensity"] for d in L if d["ground_S"] == s)
        def hot(): L = m.to_rate_engine_excited_manifold(zpl_channel="Z", hot_channel="H", zpl_window_cm_inv=gap); return sum(d["degeneracy"] for d in L.values() if d["emits"] == "Z")
        for q, f, e, tol in [("share of the lowest level", lambda: m.excited_zpl_branching_callable(window_cm_inv=gap)(T, {}), share, 1e-4), ("share in the table", lambda: float(np.mean([d["zpl_branching_fraction"] for d in m.excited_zpl_transition_table(temperature_K=T, window_cm_inv=gap)])), share, 1e-4), ("states in the emitting channel", hot, n, .1),
                ("centroid", lambda: float(m.predict_for_fit([T], {}, observable="emission_centroid_cm_inv")[0]), (em*E).sum()/em.sum(), .01)]+[(f"table, emission to S = {s}", lambda s=s: table(s), em[S == s][:, :n].sum(), 3e-4*em.sum()) for s in range(4)]+[(f"mean energy to S = {s}", lambda s=s: mean(s), (W*E)[S == s][:, :n].sum()/W[S == s][:, :n].sum(), .01) for s in ss]:
            x, why = _vruby_try(f); res += [] if x is not None and abs(x-e) < tol else [f"{q} "+(why if x is None else f"{x:.4f} (exact {e:.4f})")]
        for q, a in [(f"N(S={s})", (s,)) for s in ss]+[("N_main", ())]:
            x, why = _vruby_try(lambda: near(q, *a)); res += [] if x is not None and abs(x[0]-x[1]) < .01 else [f"label {q} "+(why if x is None else f"{x[1]:.2f} (exact {x[0]:.2f})")]
        ok &= not res; out.append(f"{tag}: "+("ok" if not res else f"WRONG in {len(res)} values, "+", ".join(res[:4])))
    B = u(4, 9)
    for nm, R in (("control, field", 0.), ("field", u(1.5, 4))):   # a field along c lifts all degeneracies of the lowest level
        own = _vruby_own(_vruby_P4, B=B); res = []
        for s in range(4) if R else (1, 2):
            x, why = _vruby_try(lambda: float(_vruby_model("4nn", _vruby_P4, R, b_ext_T=(0., 0., B)).predict_for_fit(None, {}, labels=[f"N(exc:lowest -> gnd:S={s})"])[0])); e = _vruby_top(own, R, 4.2, s, True); res += [] if x is not None and np.abs(e-x).min() < .01 else [f"S = {s} "+(why if x is None else f"{x:.2f} (exact {e[0]:.2f})")]
        ok &= not res; out.append(f"{nm}, {B} T, R = {R}, strongest line of the lowest level: "+("ok" if not res else "WRONG, "+", ".join(res) if "no field" not in res[0] else res[0][6:]))
    return ok, "; ".join(out)

@check("V16-291", "a strength cannot be negative, infinite or nan: single_ion_strength and both dipole weights are refused with ValueError on every way into the model (specification, preset with changes, dictionary, fit parameters); control: valid values are accepted and give the total emission of my own operators")
def _():
    from equipoise import ruby_pair as rp
    rng = _vruby_rng(290); out = []; ok = True; u = lambda a, b: round(float(rng.uniform(a, b)), 2); a = u(0, 2); p = _vruby_P4; T = 77.
    ways = {"specification": lambda k: rp.RubyPairModel(rp.RubyPairSpec(pair_type="4nn", **p, **k)).n_transitions(temperature_K=T), "preset": lambda k: rp.RubyPairRegistry.get_model("4nn", **p, **k).n_transitions(temperature_K=T),
            "dictionary": lambda k: rp.RubyPairModel({"pair_type": "4nn", **p, **k}).n_transitions(temperature_K=T), "fit parameters": lambda k: rp.RubyPairModel({"pair_type": "4nn", **p}).predict_for_fit([T], k, observable="emission_centroid_cm_inv")}
    for w, R in (((1., 1.), 0.), ((a, round(2-a, 2)), 0.), ((0, 2), 0.), ((1., 1.), 1), ((a, round(2-a, 2)), u(.1, 5))):
        own = _vruby_own(p, w); _w, em, _ab = _vruby_int(own, R, T); E = own[2]-own[0][:, None]; k = {"dipole_weight_sym": w[0], "dipole_weight_antisym": w[1], **({"single_ion_strength": R} if R else {})}; bad = []
        for nm, f in ways.items(): r, why = _vruby_try(lambda: f(k)); x, e, tol = (0, 0, 0) if r is None else (float(r[0]), (em*E).sum()/em.sum(), .01) if nm[0] == "f" else (sum(d["emission_intensity"] for d in r), em.sum(), 3e-4*em.sum()); bad += [] if r is not None and abs(x-e) < tol else [f"{nm} "+(why if r is None else f"{x:.4f} (exact {e:.4f})")]
        ok &= not bad; out.append(("control" if not R else "valid")+f" weights {w}, R = {R}: "+("ok" if not bad else "WRONG, "+bad[0]))
    known = "single_ion_strength" in rp.RubyPairSpec.__dataclass_fields__
    for q in ("single_ion_strength", "dipole_weight_sym", "dipole_weight_antisym"):
        if q[0] == "s" and not known: ok = False; out.append("no field single_ion_strength"); continue
        bad = []
        for v, (nm, f) in itertools.product((-u(.01, 2), math.nan, math.inf, -math.inf), ways.items()):
            try: f({q: v}); bad.append(f"{v} ({nm}) accepted")
            except ValueError: pass
            except Exception as e: bad.append(f"{v} ({nm}) {type(e).__name__}")
        ok &= not bad; out.append(f"{q}: "+("all refused" if not bad else f"{len(bad)} of 16 not refused, "+", ".join(bad[:3])))
    return ok, "; ".join(out)

@check("V16-292", "share of the pair emission inside a window above the lowest level, from the levels exported to the rate engine, when the pair also has single-ion lines: Boltzmann average of my own levels with the total strength (the exchange-induced part alone gives another value; it is printed). Repair together with V16-222; control: R = 0 at 5 K")
def _():
    from equipoise import open_system as osy
    rng = _vruby_rng(291); out = []; ok = True; u = lambda a, b: round(float(rng.uniform(a, b)), 2); P2 = dict(J_cm_inv=83.6, j_cm_inv=-9.7, D1_cm_inv=-.19, E0_cm_inv=13686.5, Delta_2E_cm_inv=29., J_a_cm_inv=-26., J_c_cm_inv=-52., V_res_cm_inv=26.6, V_res_x_cm_inv=130., Dg_exc_cm_inv=-.19)
    for tag, nm, p, w, R, win, Ts in (("control", "4nn", _vruby_P4, (1, 1), 0., 2., (5.,)), ("fourth neighbours", "4nn", _vruby_P4, (1, 1), u(.5, 4), 2., (77., 200.)), ("third neighbours", "3nn", _vruby_P3, (1, 1), u(.5, 4), 60., (77., 200.)), ("inversion centre", "2nn", P2, (0, 2), u(.3, 3), 40., (77., 200.))):
        def run():
            lv = _vruby_model(nm, p, R, dipole_weight_sym=float(w[0]), dipole_weight_antisym=float(w[1])).to_rate_engine_excited_manifold(base_energy_expr="0", A_rad_per_s=900., zpl_channel="Z", hot_channel="H", zpl_window_cm_inv=win, energy_unit="K")
            I = osy.RateEquationEngine({"unit": "K", "levels": {"P": {"manifold": lv}}, "pump": {"P": 1.}, "observables": {"Z/P": "I(Z)/P(P)", "H/P": "I(H)/P(P)"}}).solve_steady_state(np.array(Ts))["observables"]; return np.asarray(I["Z/P"])/(np.asarray(I["Z/P"])+np.asarray(I["H/P"]))
        x, why = _vruby_try(run); own = _vruby_own(p, w); f = lambda q, T: (lambda e: e[:, own[2]-own[2][0] <= win].sum()/e.sum())(_vruby_int(own, q, T)[1]); ex = np.array([f(R, T) for T in Ts])
        good = x is not None and np.abs(x/ex-1).max() < .02; ok &= good; out.append(f"{tag}, R = {R}, window {win} 1/cm, {Ts} K: "+(why if x is None else f"{x.round(4)}")+f" (exact {ex.round(4)}; exchange part alone {np.array([f(0., T) for T in Ts]).round(4)})")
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
