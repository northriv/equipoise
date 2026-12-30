#!/usr/bin/env python3
"""Acceptance checks of the series V36 (work package WP58, see AUDIT_HANDOFF_WP58.md), written against main fe08718
(verification of the repairs of WP57, commit 344edc7).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp58.py [ID ...]
References: own exact diagonalisation (energies, equal-time correlations, golden-rule relaxation rates, operator weights).
AUDIT_SEED=<integer> (default 36) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the check with at least three seeds, with and without the C++ extension.
Do not tune the code or this file to make a check pass.
"""
import os, sys, time, warnings
import numpy as np
SEED = int(os.environ.get("AUDIT_SEED", "36"))
CHECKS = []
KB = 8.617333262e-2   # meV/K
warnings.simplefilter("ignore")
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco
def _rng(k): return np.random.default_rng([SEED, 3600+k])

# ---- own exact diagonalisation of  H = sum_b S_i . J . S_j - sum_i h_i . S_i  (site 0 = first tensor factor)
_S = [np.array([[0, 1], [1, 0]], complex)/2, np.array([[0, -1j], [1j, 0]])/2, np.diag([.5, -.5]).astype(complex)]
def _ops(n): return [[np.kron(np.kron(np.eye(2**i), _S[a]), np.eye(2**(n-1-i))) for a in range(3)] for i in range(n)]
def _ham(s, bonds, jmat, h):
    H = np.zeros(s[0][0].shape, complex)
    for i, j in bonds:
        for a in range(3):
            for b in range(3):
                if jmat[a, b]: H += jmat[a, b]*s[i][a]@s[j][b]
    for i in range(len(s)):
        for a in range(3): H -= h[i][a]*s[i][a]
    return H
def _u(H, T, n): w = np.linalg.eigvalsh(H); p = np.exp(-(w-w[0])/(KB*T)); return float(p@w/p.sum()/n)
def _chain(n, periodic): return [(i, (i+1) % n) for i in range(n if periodic else n-1)]
def _rate(H, T, fluct, eta):
    """mean over the entries of `fluct` of sum_{a = x, y} int dt <dB_a(t) dB_a(0)> exp(-(eta t)^2/2)"""
    w, v = np.linalg.eigh(H); p = np.exp(-(w-w[0])/(KB*T)); p /= p.sum(); g = np.sqrt(2*np.pi)/eta*np.exp(-(w[:, None]-w[None, :])**2/(2*eta**2)); r = 0.
    for pair in fluct:
        for B in pair:
            m = v.conj().T@B@v; r += float(np.sum(p[:, None]*abs(m)**2*g))-float(p@np.diag(m).real)**2*np.sqrt(2*np.pi)/eta
    return r/len(fluct)
def _d(r): return r if isinstance(r, dict) else vars(r)

@check("V36-1", "own exact diagonalisation of the XX chain with site fields, with a vacancy and with a field along (111)")
def _():
    from equipoise import SpinModelSpec as S
    from equipoise.cross_check import compare_finite_t_solvers
    from equipoise.purification import benchmark_purification_gauges
    rng = _rng(1); n = 6; s = _ops(n); T = 8.; j = rng.uniform(.7, 1.2); xx = np.diag([j, j, 0.]); h = np.zeros((n, 3)); h[:, 2] = rng.choice([-1, 1], n)*rng.uniform(.5, 1.1, n); f = rng.uniform(.4, .8); vac = int(rng.integers(1, n-1))
    kw = dict(family="heisenberg_xyz_chain", n_sites=n, boundary="open", J=0., Jx=j, Jy=j, Jz=0.); B = _chain(n, False); m = n-1; k = [i for i in range(n) if i != vac]
    cases = (("no field", {}, _u(_ham(s, B, xx, 0*h), T, n), True), ("site fields", dict(metadata={"local_fields": h.tolist()}), _u(_ham(s, B, xx, h), T, n), False),
             ("vacancy", dict(vacancy_sites=(vac,)), _u(_ham(_ops(m), [(k.index(a), k.index(b)) for a, b in B if vac not in (a, b)], xx, np.zeros((m, 3))), T, m), False),
             ("field (111)", dict(h111=f), _u(_ham(s, B, xx, np.full((n, 3), f/np.sqrt(3))), T, n), False))
    ok = True; out = []
    for nm, x, u, free in cases:
        sp = S(**kw, **x)
        if nm in ("no field", "site fields"):
            r = _d(compare_finite_t_solvers(sp, [T], solvers=None))["runs"]; e = {q: _d(v).get("max_abs_energy_diff_meV") for q, v in r.items() if q in ("free_xx_exact", "sector_exact", "purification")}
            good = all(v is not None and v < 1e-3*abs(u) for v in e.values()) and (("free_xx_exact" in e) or not free); ok &= good
            out.append(f"{nm}, compare_finite_t_solvers: "+", ".join(f"{q} {v:.1e}" for q, v in e.items()))
        r = _d(benchmark_purification_gauges(sp, [T])); c = _d(r["candidates"][0]); err = float(c["max_abs_energy_err_meV"]); own = abs(float(np.ravel(_d(c["result"])["internal_energy_per_site_meV"])[0])-u)
        good = own < 1e-3*abs(u) and err < 1e-3*abs(u); ok &= good; out.append(f"{nm}, benchmark ({r['reference_kind']}): reported error {err:.1e}, true error {own:.1e} (u = {u:.4f})")
    return ok, "; ".join(out)+" [meV]"

@check("V36-2", "own exact connected equal-time correlations of a ring with site fields at T = 0")
def _():
    from equipoise import SpinModelSpec as S
    from equipoise.mps_dynamics import run_zero_t_mps_dynamical_structure_factor as R
    rng = _rng(2); n = 6; s = _ops(n); q = 2*np.pi/n*np.array([0., 1., 3.]); ok = True; out = []
    for nm in ("no field", "site fields"):
        while True:   # site 0 must not happen to represent the average
            h = np.zeros((n, 3)); h[:, 2] = 0. if nm == "no field" else rng.choice([-1, 1], n)*rng.uniform(.3, 1.4, n); w, v = np.linalg.eigh(_ham(s, _chain(n, True), np.eye(3), h)); g = v[:, 0]
            mean = np.array([[np.vdot(g, s[i][a]@g).real for a in range(3)] for i in range(n)]); C = np.array([[sum(np.vdot(g, s[i][a]@s[k][a]@g)-mean[i, a]*mean[k, a] for a in range(3)) for k in range(n)] for i in range(n)])
            ph = np.exp(1j*q[:, None]*np.arange(n)); full = np.einsum("qi,ik,qk->q", ph.conj(), C, ph).real/n; one = np.einsum("qi,i->q", ph.conj(), C[:, 0]).real
            if w[1]-w[0] > .25 and (nm == "no field" or np.max(abs(one-full)) > .25*np.max(full)): break
        r = R(S(family="heisenberg_xyz_chain", n_sites=n, boundary="periodic", J=1., metadata={"local_fields": h.tolist()} if h.any() else {}), q_vectors=q[:, None], omegas_meV=np.linspace(-3., 9., 121), method="tdvp2", eta_broadening_meV=.6, t_max_meV_inv=3., dt_meV_inv=.1)
        x = np.asarray(r.static_sq_total, float); d = float(np.max(abs(x-full))/np.max(full)); ok &= d < .02; out.append(f"{nm}: S(q) = {np.round(x, 4).tolist()}, exact {np.round(full, 4).tolist()}, sources {r.audit.get('source_sites')}")
    return ok, "; ".join(out)

def _t1_cases(rng):
    n = 5; s = _ops(n); B = _chain(n, True)
    while True:
        h = np.zeros((n, 3)); h[:, 2] = rng.choice([-1, 1], n)*rng.uniform(.4, 2.5, n); H = _ham(s, B, np.eye(3), h); on = [(s[i][0], s[i][1]) for i in range(n)]
        if abs(_rate(H, 8., on[:1], .6)/_rate(H, 8., on, .6)-1) > .25: break
    vac = 2; k = [i for i in range(n+1) if i != vac]; bv = [(k.index(a), k.index(b)) for a, b in _chain(n+1, True) if vac not in (a, b)]
    kw = dict(family="heisenberg_xyz_chain", boundary="periodic", J=1.)
    a = .4; tr = [tuple(s[i][c]+a*(s[(i+1) % n][c]+s[(i-1) % n][c]) for c in range(2)) for i in range(n)]; H0 = _ham(s, B, np.eye(3), 0*h)
    return (("no field", dict(kw, n_sites=n), _rate(H0, 8., on, .6), None), ("site fields", dict(kw, n_sites=n, metadata={"local_fields": h.tolist()}), _rate(H, 8., on, .6), None),
            ("vacancy", dict(kw, n_sites=n+1, vacancy_sites=(vac,)), _rate(_ham(s, bv, np.eye(3), 0*h), 8., on, .6), None),
            ("site fields, transferred hyperfine field", dict(kw, n_sites=n, metadata={"local_fields": h.tolist()}), _rate(H, 8., tr, .6), [((0.,), 1.), ((1.,), a), ((-1.,), a)]))
def _t1_verdict(rates, cases):
    base = rates[0]/cases[0][2]; out = []; ok = True   # the prefactor (gamma^2, units) is taken from the uniform ring; the other cases are held out
    for (nm, _k, own, _hb), r in list(zip(cases, rates))[1:]:
        x = r/base/own; ok &= abs(x-1) < .02; out.append(f"{nm}: 1/T1 = {x:.3f} x the average over all sites")
    return ok, "; ".join(out)

@check("V36-3", "own golden-rule relaxation rate from exact diagonalisation, averaged over all sites (ratio to the uniform ring)")
def _():
    from equipoise import SpinModelSpec as S
    from equipoise.thermo_dynamics import run_finite_t_spin_dynamics as F
    c = _t1_cases(_rng(3)); ok = True; out = []
    for m in ("exact_lehmann", "barthel_tfd"):
        r = [float(F(S(**k), [8.], method=m, t_max_meV_inv=7., dt_meV_inv=.1, eta_broadening_meV=.6, nmr_isotope="63Cu", **(dict(hyperfine_T_per_muB=1.) if hb is None else dict(hyperfine_bonds=hb))).nmr_inv_t1_s_inv[0]) for _n, k, _o, hb in c]
        good, msg = _t1_verdict(r, c); ok &= good; out.append(f"{m}: {msg}")
    return ok, " | ".join(out)

@check("V36-4", "own golden-rule relaxation rate from exact diagonalisation, averaged over all sites (ratio to the uniform ring)")
def _():
    from equipoise import SpinModelSpec as S
    from equipoise.symmetry import build_irrep_decomposition as D
    c = _t1_cases(_rng(4)); r = []
    for _n, k, _o, hb in c:
        x = D(S(**k)); fn = getattr(x, "solve_dynamical_correlations", None)
        if fn is None:
            from equipoise.symmetry import SymmetryReducedSolver as X; fn = X(S(**k)).solve_dynamical_correlations
        r.append(float(np.ravel(fn([8.], t_max_meV_inv=7., dt_meV_inv=.1, eta_broadening_meV=.6, nmr_isotope="63Cu", **(dict(hyperfine_T_per_muB=1.) if hb is None else dict(hyperfine_bonds=hb))).nmr_inv_t1_s_inv)[0]))
    return _t1_verdict(r, c)

@check("V36-5", "own exact weight of the spin-conserving operator at q and -q (ground state without inversion and time-reversal symmetry)")
def _():
    from equipoise import SpinModelSpec as S
    from equipoise.rixs_raman import compute_rixs_spectrum as R
    rng = _rng(5); n = 6; s = _ops(n); B = _chain(n, False); wl = np.linspace(-25., 45., 3501); gam = 60.; ok = True; out = []
    for nm in ("no field", "site fields"):
        while True:
            h = rng.normal(size=(n, 3))*(0. if nm == "no field" else .7); q = rng.uniform(.6, 1.4); w, v = np.linalg.eigh(_ham(s, B, np.eye(3), h)); g = v[:, 0]
            hb = [_ham(s, [b], np.eye(3), 0*h) for b in B]; Vj = [sum(hb[b] for b in (i-1, i) if 0 <= b < n-1) for i in range(n)]; own = []
            for k in (q, -q): y = sum(np.exp(-1j*k*i)*Vj[i] for i in range(n))@g/np.sqrt(n); own.append(np.vdot(y, y).real-abs(np.vdot(g, y))**2)
            if w[1]-w[0] > .3 and (nm == "no field" or abs(own[0]-own[1]) > .1*sum(own)): break
        for me in ("ucl_ed", "ucl_camps_chebyshev"):
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                try: r = R(S(family="heisenberg_xyz_chain", n_sites=n, boundary="open", J=1., metadata={"local_fields": h.tolist()} if h.any() else {}), q_vectors=[[q], [-q]], omega_loss_meV=wl, gamma_core_meV=gam, eps_in=(1., 0., 0.), eps_out=(1., 0., 0.), eta_broadening_meV=.2, method=me, n_cheb=60)
                except ValueError as e: out.append(f"{nm}, {me}: refused ({str(e)[:60]})"); ok &= nm != "no field"; continue
            told = any("q and -q" in str(x.message) or "odd in q" in str(x.message) for x in rec); x = np.asarray(r.rixs_spin_conserving_per_meV)[:, 0].sum(1)*(wl[1]-wl[0])*gam**4
            right = np.max(abs(x-own)) < .03*max(own); mean = told and np.max(abs(x-np.mean(own))) < .03*max(own); good = right or (mean and me != "ucl_ed"); ok &= bool(good and not (told and nm == "no field"))
            out.append(f"{nm}, {me}: weight at q, -q {np.round(x, 3).tolist()}, exact {np.round(own, 3).tolist()}{', says that it is the mean' if told else ''}")
    return ok, "; ".join(out)

@check("V36-6", "definition: an input that leaves the spectrum unchanged is named in a warning, an input that changes it is not")
def _():
    from equipoise import SpinModelSpec as S, run_experiment
    rng = _rng(6); v = lambda: float(rng.uniform(1.5, 4.))
    table = {"tv_chain_1d": (dict(n_sites=6), ("J", "U", "eps_f", "V_hyb"), ("t", "V")), "hubbard_1d": (dict(n_sites=4), ("J", "eps_f", "V_hyb"), ("t", "U")), "bose_hubbard_1d": (dict(n_sites=4), ("J", "eps_f", "V_hyb", "hx", "hz", "h111", "B_cubic"), ("t", "U")),
             "anderson_impurity_1d": (dict(n_sites=4), ("J", "V"), ("eps_f", "V_hyb")), "toric_code_2d": (dict(l1=2, l2=2), ("J", "Dm", "U", "Gamma"), ("Je", "hx")), "heisenberg_xyz_chain": (dict(n_sites=5, J=1.), ("U", "t", "V", "K"), ("J", "hx"))}
    def run(f, k):
        with warnings.catch_warnings(record=True) as rec: warnings.simplefilter("always"); sp = S(family=f, **k)
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); return float(run_experiment(sp, solver="ed")["observables"]["energy"]), " ".join(str(x.message) for x in rec if "not used" in str(x.message))
    silent = []; wrong = []
    for f, (base, idle, used) in table.items():
        e0, _w = run(f, base)
        for p in idle+used:
            x = (0., 0., v()) if p in ("B_cubic", "Dm") else v()
            try: e, w = run(f, {**base, p: x})
            except (ValueError, TypeError): continue   # refused: the user is told
            same = abs(e-e0) < 1e-9; named = f"{p}=" in w
            if p in idle and same and not named: silent.append(f"{f}.{p}")
            if (p in used and named) or (p in idle and not same): wrong.append(f"{f}.{p}")
    return not silent and not wrong, f"without effect and without a warning: {silent or 'none'}; warned although used: {wrong or 'none'}"

def _fermions(n):
    """annihilation operators c[spin][site] of n sites (Jordan-Wigner, own order: all up sites, then all down sites)"""
    m = 2*n; a = np.array([[0., 1.], [0., 0.]]); z = np.diag([1., -1.]); c = []
    for i in range(m):
        x = np.eye(1)
        for j in range(m): x = np.kron(x, z if j < i else a if j == i else np.eye(2))
        c.append(x)
    return c[:n], c[n:]

@check("V36-7", "own exact diagonalisation of four sites with four electrons, all values of S^z")
def _():
    from equipoise import SpinModelSpec as S, run_experiment
    rng = _rng(7); n = 4; up, dn = _fermions(n); num = lambda c: c.T@c; N = sum(num(c) for c in up+dn); Sz = (sum(num(c) for c in up)-sum(num(c) for c in dn))/2; ok = True; out = []
    def lowest(H, sz=None): d = np.isclose(np.diag(N), n) & (np.isclose(np.diag(Sz), sz) if sz is not None else True); return float(np.linalg.eigvalsh(H[np.ix_(d, d)])[0])
    hop = lambda i, j: sum(c[i].T@c[j]+c[j].T@c[i] for c in (up, dn)); t, U, V = rng.uniform(.8, 1.2), rng.uniform(3., 5.), rng.uniform(.4, .8); e = -U/2; h = rng.uniform(4., 6.)
    models = (("hubbard_1d", dict(t=t, U=U), -t*sum(hop(i, i+1) for i in range(n-1))+U*sum(num(up[i])@num(dn[i]) for i in range(n))),
              ("anderson_impurity_1d", dict(t=t, U=U, eps_f=e, V_hyb=V), e*(num(up[0])+num(dn[0]))+U*num(up[0])@num(dn[0])-V*hop(0, 1)-t*sum(hop(i, i+1) for i in range(1, n-1))))
    for f, k, H in models:
        for hz in (0., h):
            x = run_experiment(S(family=f, n_sites=n, hz=hz, **k), solver="ed"); E = float(x["observables"]["energy"]); right = lowest(H-hz*Sz); told = bool(x["observables"].get("ground_state_warning") or x["certificate"].get("ground_state_warning"))
            same = abs(E-right) < 1e-6; sector = abs(E-lowest(H, 0)) < 1e-6; ok &= bool((same and (hz > 0 or not told)) or (sector and told and hz > 0)); out.append(f"{f}, hz = {hz:.2f}: energy {E:.4f}, exact ground state {right:.4f}{', says that only one S^z was solved' if told else ''}")
    return ok, "; ".join(out)

def main():
    want = [a for a in sys.argv[1:] if not a.startswith("-")]; bad = skipped = 0
    for ident, ref, fn in CHECKS:
        if want and ident not in want: continue
        t0 = time.time()
        try: ok, msg = fn()
        except Exception as e: ok, msg = False, f"{type(e).__name__}: {str(e)[:300]}"
        ok = None if ok is None else bool(ok); bad += ok is False; skipped += ok is None   # bool(): a NumPy False is not the object False
        print(f"{'SKIP' if ok is None else 'PASS' if ok else 'FAIL'} {ident}  {msg}   [{time.time()-t0:.1f} s]\n            ref: {ref}", flush=True)
    print(f"{bad} failed, {skipped} not run"); return 1 if bad else 0
if __name__ == "__main__": sys.exit(main())
