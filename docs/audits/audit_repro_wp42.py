#!/usr/bin/env python3
"""Acceptance checks V21-1 to V21-10 (work package WP42, see AUDIT_HANDOFF_WP42.md), written against main 9ad2ab5 (= dcf0cad for this code).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp42.py [ID ...]
Every check states its reference (own calculation, closed formula, conservation law or definition); none comes from the package.
AUDIT_SEED=<integer> (default 21) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the check with at least three seeds. Do not tune the code or this file to make a check pass.
A clear ValueError is accepted where the text says "refusal ok", never for the control input.
"""
import math, os, sys, time, warnings
import numpy as np
warnings.simplefilter("ignore")
KB = 8.617333262e-5   # eV/K
SEED = int(os.environ.get("AUDIT_SEED", "21"))
CHECKS = []
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco

def _rng(k): return np.random.default_rng([SEED, 2100+k])

def _u(rng, a, b, d=3): return round(float(rng.uniform(a, b)), d)

def _try(f):
    """value (None when refused or crashed), text of the refusal ('' if none), whether it was a clear refusal, warnings"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: x, why, clear = f(), "", False
        except (ValueError, NotImplementedError) as e: x, why, clear = None, f"{type(e).__name__}: {str(e)[:90]}", True
        except Exception as e: x, why, clear = None, f"{type(e).__name__}: {str(e)[:90]}", False
    return x, why, clear, " | ".join(str(m.message) for m in w)

# ==================== melt growth

def _scheil(a, b, dE, T, fu, **k):
    from equipoise.melt_growth import CalphadLiquidModel as M, LiquidEndmemberSpec as L, SublatticePartitionSpec as P, simulate_scheil_gulliver_crystallization as f
    m = M([L("A", {"A": 1.}, 1500., .35, 0.), L("B", {"B": 1.}, 1500., .35, 0.), L("F", {"F": 1.}, 900., .1, 0.)])
    return f(m, P("AB", 1., ("A", "B"), {"A": "A", "B": "B"}, {"A": 0., "B": dE}), {"A": a, "B": b, "F": 1.}, list(T), list(fu), **k)

@check("V21-1", "conservation: when all solutes have crystallised and the programme goes on with solvent evaporation only, the liquid left is the solvent minus the evaporated amount and the crystal stays as it was; controls: the same programme ending at 90 %, and one that evaporates more solvent than there is (refusal expected)")
def _():
    rng = _rng(1); ok = True; out = []
    for all_ in (True, True, False):
        a, b, dE, v = _u(rng, .2, .4), _u(rng, .15, .3), _u(rng, .02, .07), _u(rng, .05, .12); s = a+b if all_ else .9*(a+b); fu = [0, .5*s, s, s, s]; ev = [0, v, 2*v, 3*v, 4*v]
        r, why, _c, _w = _try(lambda: _scheil(a, b, dE, np.linspace(1300, 1100, 5), fu, evaporated_solvent_moles_schedule={"F": ev})); d = math.inf if r is None else max(abs(x.remaining_liquid_moles-(1+a+b-f-e)) for x, f, e in zip(r.steps, fu, ev)); y = math.inf if r is None else abs(r.steps[-1].cumulative_site_fractions["A"]-r.steps[2].cumulative_site_fractions["A"])
        good = d < 1e-6 and y < 1e-6; ok &= good; out.append(f"{'all' if all_ else '90 % (control)'}: {why or f'liquid to {d:.0e} mol, crystal to {y:.0e}'}")
    r, why, clear, _w = _try(lambda: _scheil(.3, .2, .05, np.linspace(1300, 1100, 5), [0, .25, .5, .5, .5], evaporated_solvent_moles_schedule={"F": [0, .2, .4, .8, 1.2]})); ok &= clear; out.append(f"too much evaporation (control): {'refused' if clear else why or 'accepted'}")
    return ok, "; ".join(out)

@check("V21-2", "closed limit of the Scheil equation: the last solid of a melt that crystallises completely is the pure rejected species, so the largest drift equals the first site fraction of the preferred species, aK/(aK+b) with K = exp(dE/kT) (5 %, for every number of schedule points; dE is large enough here that the limit is reached well before the end), and a drift limit of 0.02 is passed before the end; control: 99.999 % crystallised, same limit")
def _():
    rng = _rng(2); ok = True; out = []; a, b, dE = _u(rng, .2, .4), _u(rng, .15, .3), _u(rng, .05, .08); q = a*math.exp(dE/(KB*1300)); y0 = q/(q+b)
    for f, n in ((1., 2), (1., 3), (1., 6), (1., 11), (.99999, 2), (.99999, 6)):
        r, why, _c, _w = _try(lambda: _scheil(a, b, dE, np.linspace(1300, 1100, n), np.linspace(0, f*(a+b), n))); d = None if r is None else r.max_instantaneous_drift; T = None if r is None else r.decant_temperature_for_drift_limit_K; good = r is not None and abs(d/y0-1) < .05 and T is not None and T > 1101; ok &= good; out.append(f"{'all' if f == 1. else '99.999 % (control)'}, {n} points: {why or f'drift {d:.3f}, limit passed at {T if T is None else round(T)} K'}")
    return ok, f"exact drift {y0:.3f}; "+"; ".join(out)

# ==================== leaching

def _psi(s, pH, E, a, T=298.15):
    """own energy of a species (eV) with open H2O, H+ and electrons"""
    k = KB*T; c = s.composition; o, h = c.get("O", 0), c.get("H", 0); return s.standard_gibbs_formation_eV+(k*math.log(a) if s.phase_type == "aqueous" else 0)+o*237.14/96.48533212-(2*o-h)*k*math.log(10)*pH-(2*o-h+s.charge)*E

@check("V21-3", "own balance with tabulated formation energies (kJ/mol: AgCl -109.8, AgCl2- -215.4, Ag+ 77.1, Cl- -131.2): silver in chloride solution above the oxidation potential is covered by AgCl, so the energy gained by washing it off is that of AgCl + Cl- -> AgCl2-, not that of bare silver; no window when this is below the 50 meV asked for, else the own value (refusal ok); control: 1 M chloride without AgCl in the pool")
def _():
    from equipoise import PourbaixSpeciesSpec as P, find_selective_leaching_window as W
    rng = _rng(3); k = KB*298.15; ok = True; out = []; kj = lambda n, t, c, g, z=0: P.from_kJ_per_mol(n, t, c, g, z); E = lambda pH: .879
    def pool(cl, agcl=True):
        p = [P("Ag", "solid", {"Ag": 1.}, 0.), kj("Ag2O", "solid", {"Ag": 2., "O": 1.}, -11.2), kj("Ag+", "aqueous", {"Ag": 1.}, 77.107, 1), kj("AgCl2-", "aqueous", {"Ag": 1., "Cl": 2.}, -215.4, -1), P("Cl-", "aqueous", {"Cl": 1.}, -131.228/96.48533212+k*math.log(cl/1e-6), charge=-1), kj("TiO2", "solid", {"Ti": 1., "O": 2.}, -888.8), kj("TiO2+", "aqueous", {"Ti": 1., "O": 1.}, -577.4, 2)]
        return p+([kj("AgCl", "solid", {"Ag": 1., "Cl": 1.}, -109.789)] if agcl else [])
    for cl, sol in ((_u(rng, .03, .1), True), (_u(rng, .1, .18), True), (_u(rng, .5, 2.), True), (1., False)):
        p = pool(cl, sol); g = {s.name: _psi(s, 0., .879, 1e-6) for s in p}; m = g["Cl-"]; aq = min(g["Ag+"], g["AgCl2-"]-2*m); so = min([g["Ag"], g["Ag2O"]/2]+([g["AgCl"]-m] if sol else [])); own = 1e3*(so-aq)
        r, why, clear, _w = _try(lambda: W(p, "TiO2", "Ag", [0.], eh_V_for_pH_fn=E, available_ligand_elements=("Cl",))); x = None if r is None else r.flux_dissolution_at_optimum_meV_per_atom; good = (clear and sol) or (r is not None and ((not r.has_selective_window) if own < 50 else (r.has_selective_window and abs(x-own) < 1.))); ok &= good
        out.append(f"{cl} M Cl-{'' if sol else ', no AgCl (control)'}: {why or (r.status+('' if x is None else f' {x:.0f} meV'))} (exact {own:.0f} meV)")
    return ok, "; ".join(out)

@check("V21-4", "documented unit [meV / non-(O,H) atom]: a flux X2YCl5 that holds the ligand has 8 such atoms; the energy gained is the own energy per formula unit over 8, with and without the ligand being declared available, and the window opens when it exceeds 50 meV (refusal ok with the ligand); control: a flux without the ligand")
def _():
    from equipoise import PourbaixSpeciesSpec as P, find_selective_leaching_window as W
    rng = _rng(4); ok = True; out = []; T = [P("T", "solid", {"T": 1., "O": 2.}, -9.), P("T+", "aqueous", {"T": 1.}, 0., charge=1)]; cl = P("Cl-", "aqueous", {"Cl": 1.}, -1.36, charge=-1); X = P("X+", "aqueous", {"X": 1.}, -2.93, charge=1); Y = P("Y3+", "aqueous", {"Y": 1.}, -5.6, charge=3); pH, E = 0., .879
    for want in (_u(rng, 22, 40, 1), _u(rng, 60, 90, 1), None):
        g = lambda s: _psi(s, pH, E, 1.); aq = 2*g(X)+g(Y)+5*g(cl)
        F, own = (P("F", "solid", {"X": 2., "Y": 1., "Cl": 5.}, aq+8*want/1e3), want) if want else (P("F", "solid", {"X": 2., "Y": 1.}, 2*g(X)+g(Y)+3*.08), 80.)
        for lig in ((), ("Cl",)):
            r, why, clear, _w = _try(lambda: W([F, X, Y, cl, *T], "T", "F", [pH], eh_V_for_pH_fn=lambda q: E, available_ligand_elements=lig, aqueous_activity_M=1.)); x = None if r is None else r.flux_dissolution_at_optimum_meV_per_atom; good = (clear and bool(lig)) or (r is not None and ((not r.has_selective_window) if own < 50 else (r.has_selective_window and abs(x-own) < 1.))); ok &= good
            out.append(f"{'X2YCl5' if want else 'X2Y (control)'}, ligand {'declared' if lig else 'not declared'}: {why or (r.status+('' if x is None else f' {x:.1f} meV'))} (exact {own:.1f} meV)")
    return ok, "; ".join(out)

# ==================== powder diffraction

def _cub(a, el="Al", fcc=True):
    from equipoise import CrystalSite, CrystalStructure
    return CrystalStructure(np.diag([a, a, a]), [CrystalSite(i, f"{el}{i}", el, p, tuple(a*x for x in p)) for i, p in enumerate([(0., 0., 0.), (0., .5, .5), (.5, 0., .5), (.5, .5, 0.)][:4 if fcc else 1])], formula=el)

def _sim(s, lo, hi, step=.05, **k):
    from equipoise import simulate_powder_xrd as f
    return f(s, two_theta_min_deg=lo, two_theta_max_deg=hi, step_deg=step, **k)

@check("V21-5", "definition: the intensity at an angle does not depend on the window that is computed (1 % of the largest value, against a window up to 179.8 degrees), also when a line lies near back-scattering, where size broadening grows as 1/cos(theta); controls: windows below 90 degrees, and no size broadening")
def _():
    rng = _rng(5); lam = 1.5406; ok = True; out = []
    for L, w, N in ((10., (80., 120.), 13), (10., (100., 140.), 13), (5., (100., 140.), 10), (20., (100., 140.), 17), (10., (30., 60.), 13), (None, (100., 140.), 13)):
        tt = _u(rng, 177.3, 178.8, 2); a = lam*math.sqrt(N)/(2*math.sin(math.radians(tt/2))); s = _cub(a, fcc=False); k = {} if L is None else dict(crystallite_size_nm=L); n, r = _sim(s, *w, .1, **k), _sim(s, 5., 179.8, .1, **k); y = np.interp(n.two_theta_grid_deg, r.two_theta_grid_deg, r.absolute_profile_intensity); m = float(abs(n.absolute_profile_intensity-y).max()/y.max()); ok &= m < .01
        out.append(f"line at {tt}, size {L} nm, {w[0]:.0f}-{w[1]:.0f}{' (control)' if L is None or w[1] < 90 else ''}: {100*m:.1f} %")
    return ok, "difference between the windows: "+"; ".join(out)

def _unmix(x, y, A, B, **k):
    from equipoise import unmix_multiphase_xrd_weights as f
    return f(x, y, [A, B], phase_names=["P", "Q"], **k)

@check("V21-6", "repeated drawings: the reported error of a volume fraction equals the scatter of the fitted values over 80 noise drawings (ratio between 0.65 and 1.5, the scatter itself is known to 8 %), for counting (Poisson) statistics; control: noise of constant size")
def _():
    rng = _rng(6); A, B = _sim(_cub(4.05), 25., 80., .1), _sim(_cub(3.61, "Cu"), 25., 80., .1); x = _u(rng, .4, .7); y0 = x*A.absolute_profile_intensity+(1-x)*B.absolute_profile_intensity; y0 = y0/y0.max(); ok = True; out = []
    for kind in ("counting", "constant (control)"):
        v = [(r.volume_fractions["P"], r.volume_fraction_errors["P"]) for r in (_unmix(A.two_theta_grid_deg, rng.poisson(3000*y0+20.).astype(float) if kind == "counting" else y0+.02*rng.normal(size=y0.size), A, B, refine_lattice_strain=False, refine_peak_width=False) for _ in range(80))]; f, e = np.array(v).T; q = f.std(ddof=1)/e.mean(); good = .65 < q < 1.5; ok &= good; out.append(f"{kind}: scatter {f.std(ddof=1):.5f}, reported {e.mean():.5f} (ratio {q:.2f})")
    return ok, "; ".join(out)

def _mix(rng, e1, e2, da, noise, x, strain, a=None):
    """noisy pattern of two fcc metals whose lattices are strained, the two reference patterns, and the residual of the exact patterns (own linear fit of two scales and a straight background)"""
    a = a or float(rng.uniform(3.8, 4.1)); q = rng.uniform(-strain, strain, 2) if strain else (0., 0.); w = (30., 110.); A, B = _sim(_cub(a, e1), *w), _sim(_cub(a*(1+da), e2), *w); s, t = (_sim(_cub(c*(1+z), e), *w).absolute_profile_intensity for c, z, e in ((a, q[0], e1), (a*(1+da), q[1], e2))); y = x*s+(1-x)*t; m = y.max(); y = y/m+noise*rng.normal(size=y.size); M = np.column_stack([s/m, t/m, np.ones_like(y), A.two_theta_grid_deg])
    return A, B, y, float(np.linalg.norm(y-M@np.linalg.lstsq(M, y, rcond=None)[0]))

@check("V21-7", "own fit with the exact patterns: the returned fit of two metals with nearly equal, slightly strained lattices is never 5 sigma worse (chi^2 larger by 25) than the exact patterns with best scales (at most 2 of 48, as a search can miss a minimum now and then); control: lattices 4 % apart")
def _():
    rng = _rng(7); out = []; bad = {}; ok = True
    for nm, da, n in (("0.2 % apart", .002, 48), ("4 % apart (control)", .04, 6)):
        k = 0; ex = ""
        for _ in range(n):
            e = [str(z) for z in rng.permutation(["Ag", "Au"])]; x = _u(rng, .25, .75, 2); A, B, y, rt = _mix(rng, *e, da, .003, x, .004); r = _unmix(A.two_theta_grid_deg, y, A, B); c = (float(np.linalg.norm(y-r.fitted_intensity))**2-rt**2)/.003**2
            if c > 25: k += 1; ex = ex or f" (e.g. true fraction {x}, returned {r.volume_fractions['P']:.3f} +- {r.volume_fraction_errors['P']:.3f}, chi^2 larger by {c:.0f})"
        ok &= k <= (2 if n == 48 else 0); out.append(f"{nm}: {k} of {n} fits worse than the exact patterns{ex}")
    return ok, "; ".join(out)

# strained Al/Pt and Al/Au pairs that dcf0cad calls identifiable although the answer is wrong: (metals, lattice difference, fraction, noise, seed of the drawing)
_WRONG = ((('Al', 'Au'), 0.0025, 0.51, 0.007, 100001), (('Al', 'Pt'), 0.0026, 0.39, 0.004, 100004), (('Al', 'Pt'), 0.0016, 0.56, 0.007, 100006), (('Al', 'Pt'), 0.0024, 0.57, 0.004, 100016), (('Al', 'Pt'), 0.003, 0.79, 0.004, 100028), (('Al', 'Au'), 0.0028, 0.56, 0.007, 100058), (('Al', 'Au'), 0.0034, 0.59, 0.005, 100063), (('Al', 'Au'), 0.0026, 0.51, 0.005, 100064))

@check("V21-8", "the mixture that was put in: a fraction that is off by more than 0.15 and by more than 4 reported errors is not called identifiable without a warning (8 mixtures of Al with Pt or Au found by a search on dcf0cad, at most 1 may remain); control: lattices 2 % apart are called identifiable and are right (0.05 or 4 reported errors)")
def _():
    rng = _rng(8); k = 0; ex = ""; ok = True; out = []
    for e, da, x, noise, sd in _WRONG:
        A, B, y, _rt = _mix(np.random.default_rng(sd), *e, da, noise, x, .003); r = _unmix(A.two_theta_grid_deg, y, A, B); f, s = r.volume_fractions["P"], r.volume_fraction_errors["P"]
        if r.is_identifiable and not r.warnings and abs(f-x) > max(.15, 4*s): k += 1; ex = ex or f" (e.g. {e[0]}/{e[1]}, true {x}, returned {f:.3f} +- {s:.3f})"
    ok &= k <= 1; out.append(f"wrong and called identifiable: {k} of {len(_WRONG)}{ex}"); g = 0
    for _ in range(6): x = _u(rng, .3, .7, 2); A, B, y, _rt = _mix(rng, "Al", str(rng.choice(["Pt", "Au"])), .02, .002, x, .003); r = _unmix(A.two_theta_grid_deg, y, A, B); g += r.is_identifiable and abs(r.volume_fractions["P"]-x) < max(.05, 4*r.volume_fraction_errors["P"])
    ok &= g >= 5; out.append(f"2 % apart (control): {g} of 6 right and identifiable"); return ok, "; ".join(out)

@check("V21-9", "own scan of both lattice constants (177 x 177 values, in steps of 5e-5 up to 0.3 % and 2.5e-4 up to 1 %, best scales and background for each): when every fraction that differs by 0.1 or more is excluded at 5 sigma (chi^2 larger by 25), the fraction is identifiable; control: two metals with the same lattice are never called identifiable")
def _():
    rng = _rng(9); g = np.unique(np.r_[np.linspace(-.01, .01, 81), np.linspace(-.003, .003, 121)].round(6)); n = k = 0; ex = ""
    def scan(A, B, y, a, da, e, noise):
        """smallest chi^2 over the lattice constants, for the best fraction and for the fractions at least 0.1 away from it"""
        t = A.two_theta_grid_deg; Q = np.linalg.qr(np.column_stack([np.ones_like(t), t]))[0]; p = lambda z: z-Q@(Q.T@z); y = p(y); C = [np.column_stack([p(_sim(_cub(c*(1+z), el), 30., 110.).absolute_profile_intensity) for z in g]) for c, el in ((a, e[0]), (a*(1+da), e[1]))]; aa, bb = (C[0]**2).sum(0)[:, None], (C[1]**2).sum(0)[None]; ab = C[0].T@C[1]; ay, by = (C[0].T@y)[:, None], (C[1].T@y)[None]
        fs = np.arange(0., 1.0001, .02); c = np.array([(y@y-np.maximum(f*ay+(1-f)*by, 0)**2/(f*f*aa+2*f*(1-f)*ab+(1-f)**2*bb)).min() for f in fs])/noise**2; i = int(c.argmin()); return fs[i], c[abs(fs-fs[i]) >= .0999].min()-c[i]
    for _ in range(60):
        if n == 12: break
        e = [str(z) for z in rng.permutation(["Au", "Ag"])]; a, x, da, noise = 4.08, _u(rng, .35, .65, 2), _u(rng, .0018, .0025, 4), .01; A, B, y, _rt = _mix(rng, *e, da, noise, x, 0., a); f, gap = scan(A, B, y, a, da, e, noise)
        if gap < 25: continue     # not determined by the data: nothing is asked
        n += 1; r = _unmix(A.two_theta_grid_deg, y, A, B, refine_peak_width=False)
        if not r.is_identifiable: k += 1; ex = ex or f" (e.g. fraction {f:.2f} by the own scan, others excluded by chi^2 {gap:.0f}; warning: {(r.warnings or ('',))[0][:70]}...)"
    ok = n >= 6 and not k
    c = 0
    for _ in range(3): A, B, y, _rt = _mix(rng, "Au", "Ag", 0., .01, .6, 0., 4.08); c += _unmix(A.two_theta_grid_deg, y, A, B, refine_peak_width=False).is_identifiable
    return ok and not c, f"{k} of {n} well-determined mixtures called not identifiable{ex}; same lattice (control): {c} of 3 called identifiable"

# ==================== FLEX

@check("V21-10", "definition: an instability search whose gap solver cannot get more iterations because of its own memory limit (4 GB) returns a result with the status, not an exception; the limit is scaled down here so that a small model meets it (100 iterations fit, more do not), as 48 x 48 momenta with 180 or more frequencies do by themselves; controls: no limit, same model")
def _():
    from equipoise import WannierTightBinding as TB, find_pairing_instability_temperature as F, fluctuation_flex_gap as G, fluctuation_pairing as Q
    rng = _rng(10); m = 6; U = _u(rng, 2.95, 3.05); h = {r: -np.eye(m) for r in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))}; h[(0, 0, 0)] = -.02*(np.eye(m, k=1)+np.eye(m, k=-1)); R = sorted(h); tb = TB(num_wann=m, r_vectors=np.array(R, dtype=np.int64), ndegen=np.ones(len(R), dtype=np.int64), h_r_meV=np.array([h[r] for r in R], complex), orbital_site_indices=list(range(m)), orbital_labels=[f"o{i}" for i in range(m)])
    run = lambda: F(tb, Q.hubbard_kernel(list(range(m)), U), kT_min=.05, kT_max=.15, density=.85*m, nk=4, target_eigenvalue=.32, n_freq_max=24, solver="flex"); orig = G.solve_flex_gap; out = []; ok = True
    def small(fr, *a, **k): k["max_bytes"] = 16*(fr.state.h_k.size+fr.green.size)*104+96*fr.green.size; return orig(fr, *a, **k)
    for lim in (True, False):
        G.solve_flex_gap = small if lim else orig
        try: r, why, _c, _w = _try(run)
        finally: G.solve_flex_gap = orig
        ok &= r is not None and bool(r.points) and (lim or r.status == "instability_found"); out.append(f"{'limit reached' if lim else 'no limit (control)'}: {why or r.status}")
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
