#!/usr/bin/env python3
"""Acceptance checks V19-1 to V19-13 (work package WP40, see AUDIT_HANDOFF_WP40.md), written against main 612a1ec.

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp40.py [ID ...]
Every check states its reference (own calculation, closed formula, conservation law or definition); none comes from the package.
AUDIT_SEED=<integer> (default 19) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the check with at least three seeds. Do not tune the code or this file to make a check pass.
A clear ValueError is accepted where the text says "refusal ok", a warning where it says "warning ok", never for the control input.
V19-11 to V19-13 pass on 612a1ec: they guard repairs of 11e34b2 and 612a1ec (they fail on 21e9c95). No test of the repository protects those of V19-11 and V19-12.
"""
import itertools, math, os, sys, time, warnings
import numpy as np
warnings.simplefilter("ignore")
KB = 8.617333262e-5   # eV/K
SEED = int(os.environ.get("AUDIT_SEED", "19"))
CHECKS = []
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco

def _rng(k): return np.random.default_rng([SEED, 1900+k])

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

def _melt():
    from equipoise.melt_growth import CalphadLiquidModel, LiquidEndmemberSpec as L
    return CalphadLiquidModel([L("A", {"A": 1.}, 1500., .35, 0.), L("B", {"B": 1.}, 1500., .35, 0.), L("F", {"F": 1.}, 900., .1, 0.)])

def _scheil(nA, nB, dE, fu, T=(1300., 1100.), n=11, **k):
    from equipoise.melt_growth import SublatticePartitionSpec as P, simulate_scheil_gulliver_crystallization as f
    r = f(_melt(), P("AB", 1., ("A", "B"), {"A": "A", "B": "B"}, {"A": 0., "B": dE}), {"A": nA, "B": nB, "F": 1.}, list(np.linspace(*T, n)), list(np.linspace(0., fu, n)), **k); return r.steps[-1]

@check("V19-1", "conservation of the solutes: when everything crystallises the crystal has the composition of the melt, and a trace element that the crystal strongly prefers (exp(-dE/kT) > 1e4) is taken up completely; controls: 90 % crystallised, solute balance; a schedule that evaporates more B than the crystal leaves is refused")
def _():
    rng = _rng(1); a, b = _u(rng, .2, .4), _u(rng, .15, .35); ok = True; out = []
    for dE in (0., _u(rng, .01, .03), _u(rng, .04, .07), -_u(rng, .08, .12)):
        s, why, _c, _w = _try(lambda: _scheil(a, b, dE, a+b)); x = None if s is None else s.cumulative_site_fractions["A"]; good = s is not None and abs(x-a/(a+b)) < 1e-4 and abs(s.solid_fraction_of_solute-1) < 1e-6; ok &= good; out.append(f"dE = {dE}, all: {why or round(x, 5)} (exact {a/(a+b):.5f})")
    for dE in (-_u(rng, 1.1, 1.3), -_u(rng, 1.4, 2.)):
        s, why, _c, _w = _try(lambda: _scheil(.5, 1e-3, dE, .4, n=6)); x = None if s is None else s.cumulative_site_fractions["B"]*.4; good = s is not None and abs(x-1e-3) < 1e-6; ok &= good; out.append(f"trace, dE = {dE}: {why or f'{x:.3e}'} (exact 1e-3)")
    s = _scheil(a, b, .04, .9*(a+b)); bal = max(abs(s.cumulative_site_fractions[k]*.9*(a+b)+s.melt_mole_fractions[k]*s.remaining_liquid_moles-v) for k, v in (("A", a), ("B", b))); ok &= bal < 1e-9 and abs(s.solid_fraction_of_solute-.9) < 1e-9; out.append(f"90 % (control): balance to {bal:.0e}")
    s, why, clear, _w = _try(lambda: _scheil(.3, .1, -.3, .3, evaporated_solvent_moles_schedule={"B": list(np.linspace(0, .08, 11))})); ok &= clear; out.append(f"impossible evaporation (control): {'refused' if clear else why or 'accepted'}")
    return ok, "; ".join(out)

# ==================== synthesis

def _phases(e):
    from equipoise import SynthesisPhaseSpec as S
    return [S("AO", {"A": 1, "O": 1}, e["AO"]), S("AO2", {"A": 1, "O": 2}, e["AO2"]), S("ACO3", {"A": 1, "C": 1, "O": 3}, e["ACO3"]), S("BO2", {"B": 1, "O": 2}, e["BO2"]), S("ABO3", {"A": 1, "B": 1, "O": 3}, e["ABO3"])]

@check("V19-2", "own stoichiometry with O and C open: the driving force of a precursor set that can be mixed in several ways does not depend on the order in which the precursors are written, lies between the values of the pure recipes, and the user is told that the recipe is not unique (or refusal ok); control: sets with one recipe have the own value")
def _():
    from equipoise import rank_precursor_reaction_pathways as R
    rng = _rng(2); mu = {"O": -_u(rng, .8, 1.6), "C": -_u(rng, 1.5, 2.5)}; e = {"AO": -_u(rng, 5.2, 5.8), "BO2": -_u(rng, 9.2, 9.8)}; e["ABO3"] = e["AO"]+e["BO2"]-_u(rng, 2.5, 3.); e["AO2"] = e["AO"]+mu["O"]+_u(rng, .2, .5); e["ACO3"] = e["AO"]+mu["C"]+2*mu["O"]-_u(rng, .3, .7); ph = _phases(e)
    g = lambda n, no, nc: e[n]-no*mu["O"]-nc*mu["C"]; G = {"AO": g("AO", 1, 0), "AO2": g("AO2", 2, 0), "ACO3": g("ACO3", 3, 1), "BO2": g("BO2", 2, 0)}; T = g("ABO3", 3, 0); own = {k: 1e3*(T-G[k]-G["BO2"])/2 for k in ("AO", "AO2", "ACO3")}; ok = True; out = []
    f = lambda p: R(ph, "ABO3", [p], 1200., open_chemical_potentials_eV=mu)[0]
    for k in own: x = f((k, "BO2")).total_driving_force_meV_per_atom; ok &= abs(x-own[k]) < 1e-3; out.append(f"{k} + BO2 (control): {x:.2f} (exact {own[k]:.2f})")
    for s in (("AO", "ACO3", "BO2"), ("AO", "AO2", "BO2"), ("AO", "AO2", "ACO3", "BO2")):
        z = [_try(lambda p=p: f(p)) for p in list(itertools.permutations(s))[::1 if len(s) == 3 else 5]]
        if all(c for _x, _y, c, _w in z): out.append(f"{'/'.join(s)}: refused"); continue
        v = [x.total_driving_force_meV_per_atom for x, *_ in z if x is not None]; r = [own[k] for k in s if k != "BO2"]; told = all(x is not None and "unique" in " ".join(x.warnings)+w for x, _y, _c, w in z)
        good = len(v) == len(z) and max(v)-min(v) < 1e-3 and min(r)-1e-3 <= min(v) and max(v) <= max(r)+1e-3 and told; ok &= good; out.append(f"{'/'.join(s)}: {min(v):.1f} to {max(v):.1f} over the orders (pure recipes {min(r):.1f} to {max(r):.1f}){'' if told else ', not told that the recipe is not unique'}")
    return ok, "driving force in meV/atom: "+"; ".join(out)

@check("V19-3", "definition: an ampoule above the softening point is not safe (is_safe is False), also when the pressure outside is larger than inside; controls below the softening point: own Lame stresses with more pressure inside decide between safe and unsafe, and with more pressure outside is_safe is not True")
def _():
    from equipoise import audit_sealed_ampoule_pressure_safety as f
    rng = _rng(3); ri, ro = 5., _u(rng, 6., 7.5); ok = True; out = []
    for T, pi, want in ((_u(rng, 1500, 1700, 0), .01, "no"), (_u(rng, 1500, 1700, 0), _u(rng, .3, .9), "no"), (_u(rng, 1500, 1700, 0), 2., "no"), (300., .01, "open"), (1000., _u(rng, 1.5, 3.), "lame"), (1000., _u(rng, 60., 90.), "lame")):
        r = f(inner_diameter_mm=2*ri, outer_diameter_mm=2*ro, temperature_K=T, internal_pressure_bar=pi); hoop = .1*((pi*ri**2-ro**2)+(pi-1)*ro**2)/(ro**2-ri**2); s = r.is_safe
        good = (s is False) if want == "no" else (s is not True) if want == "open" else (s is (48./hoop >= 4.)); ok &= good; out.append(f"{T:.0f} K, {pi} bar inside{'' if want == 'no' and pi < 1 else ' (control)'}: is_safe = {s}")
    return ok, "; ".join(out)

@check("V19-4", "own electrode potential: Au + 4 Cl- -> AuCl4- + 3 e- at pH 0 with 1 M ions, G = 3 e (Eh - E0) and E0 from the formation energies; Au must not be called stable with complete data above E0 when Cl is declared available (refusal or incomplete coverage ok); controls: Au3+ alone, own potential, without the argument")
def _():
    from equipoise import PourbaixSpeciesSpec as P, evaluate_pourbaix_stability_point as f, find_selective_leaching_window as W
    rng = _rng(4); gC, gX = -_u(rng, 1.3, 1.42), -_u(rng, 2.35, 2.5); g3 = 4.49; E0, E3 = (gX-4*gC)/3, g3/3; ok = True; out = []
    pool = [P("Au", "solid", {"Au": 1.}, 0.), P("Au3", "aqueous", {"Au": 1.}, g3, charge=3), P("AuCl4", "aqueous", {"Au": 1., "Cl": 4.}, gX, charge=-1), P("Cl", "aqueous", {"Cl": 1.}, gC, charge=-1)]
    for d in (-.2, _u(rng, .1, .2)):
        r = f([pool[0], pool[1]], "Au", 0., E3+d, aqueous_activity_M=1.); own = max(0., 3e3*d); x = r.energy_above_pourbaix_hull_meV_per_atom; ok &= abs(x-own) < 1.; out.append(f"Au3+ at Eh = {E3+d:.2f} V (control): {x:.0f} meV (exact {own:.0f})")
    for d in (_u(rng, .1, .25), _u(rng, .35, .47)):
        r, why, clear, _w = _try(lambda: f(pool, "Au", 0., E0+d, aqueous_activity_M=1., available_ligand_elements=("Cl",))); own = 3e3*d; good = clear or (r is not None and (abs(r.energy_above_pourbaix_hull_meV_per_atom-own) < 1. or not r.has_complete_aqueous_coverage)); ok &= good
        out.append(f"AuCl4- at Eh = {E0+d:.2f} V: " + (why if r is None else f"{r.energy_above_pourbaix_hull_meV_per_atom:.0f} meV, complete data = {r.has_complete_aqueous_coverage}") + f" (exact {own:.0f} meV)")
    t = [P("M", "solid", {"M": 1.}, -5.), P("Maq", "aqueous", {"M": 1.}, -1.)]
    r, why, clear, w = _try(lambda: W([pool[0], *pool[2:], *t], "M", "Au", [0., 1.], eh_V_for_pH_fn=lambda ph: E0+.4, aqueous_activity_M=1., available_ligand_elements=("Cl",))); told = clear or (r is not None and (r.has_selective_window or r.status == "unknown" or bool(r.warnings) or bool(w))); ok &= told; out.append("washing gold off a stable solid: "+(why or f"{r.status}, {len(r.warnings)} warnings")+" (exact: a window)")
    return ok, "; ".join(out)

# ==================== powder diffraction

def _cubic(a):
    from equipoise import CrystalSite, CrystalStructure
    return CrystalStructure(np.diag([a, a, a]), [CrystalSite(0, "Al0", "Al", (0., 0., 0.), (0., 0., 0.))], formula="Al")

@check("V19-5", "definition: the intensity at an angle does not depend on the window that is computed (narrow window against a wide one on the same angles, 1 % of the largest value), also for broad lines of small crystallites; control: no size broadening")
def _():
    from equipoise import simulate_powder_xrd as f
    rng = _rng(5); s = _cubic(_u(rng, 3.9, 4.1)); ok = True; out = []
    for L in (None, _u(rng, 6., 9., 1), _u(rng, 3., 5., 1), 2.):
        k = dict(step_deg=.05, pseudo_voigt_eta=1., **({} if L is None else {"crystallite_size_nm": L})); w = f(s, two_theta_min_deg=5., two_theta_max_deg=110., **k); m = 0.
        for lo, hi in ((24., 42.), (26., 37.), (40., 44.)):
            n = f(s, two_theta_min_deg=lo, two_theta_max_deg=hi, **k); y = np.interp(n.two_theta_grid_deg, w.two_theta_grid_deg, w.absolute_profile_intensity); m = max(m, float(np.max(abs(n.absolute_profile_intensity-y))/y.max()))
        ok &= m < .01; out.append(f"{'no size broadening (control)' if L is None else f'{L} nm'}: {100*m:.2f} %")
    return ok, "largest difference over three windows: "+"; ".join(out)

def _mix(rng, a, da, x, n, **k):
    from equipoise import simulate_powder_xrd as f, unmix_multiphase_xrd_weights as U
    g = dict(two_theta_min_deg=20., two_theta_max_deg=80., step_deg=.05); A, B = f(_cubic(a), **g), f(_cubic(a*(1+da)), **g); y = x*A.absolute_profile_intensity+(1-x)*B.absolute_profile_intensity
    return [U(A.two_theta_grid_deg, y+.01*y.max()*rng.normal(size=y.size), [A, B], phase_names=["P", "Q"], **k) for _ in range(n)]

@check("V19-6", "own noise repetitions: when 1 % noise makes the fitted fraction scatter by more than 0.15, the result must not be called identifiable (warning ok); controls: phases that differ by 1 % and 5 % in a are identifiable and give the fraction within 0.03")
def _():
    rng = _rng(6); a, x = _u(rng, 3.9, 4.1), _u(rng, .4, .6); ok = True; out = []
    for da in (.05, .01, 1e-5, 1e-6):
        r = _mix(rng, a, da, x, 14, refine_lattice_strain=False, refine_peak_width=False); f = np.array([z.volume_fractions["P"] for z in r]); sd = float(np.std(f)); said = sum(z.is_identifiable and not z.warnings for z in r); con = da >= .01
        good = (said == len(r) and float(np.max(abs(f-x))) < .03) if con else (sd <= .15 or said <= 1); ok &= good; out.append(f"da/a = {da}{' (control)' if con else ''}: {f.mean():.2f} +- {sd:.2f}, identifiable in {said} of {len(r)}")
    return ok, f"true fraction {x}: "+"; ".join(out)

@check("V19-7", "own mixture: with lattice refinement (default) two phases that differ by less than the allowed strain can change places; a fraction that is wrong by more than 0.15 must not be called identifiable (warning ok); control: phases that differ by 5 %")
def _():
    rng = _rng(7); a, x = _u(rng, 3.9, 4.1), .7; ok = True; out = []
    for da in (.05, 1e-3, 3e-3):
        r = _mix(rng, a, da, x, 5); f = np.array([z.volume_fractions["P"] for z in r]); bad = sum(abs(z.volume_fractions["P"]-x) > .15 and z.is_identifiable and not z.warnings for z in r); con = da == .05; good = bad == 0 and (not con or (all(z.is_identifiable for z in r) and float(np.max(abs(f-x))) < .03)); ok &= good; out.append(f"da/a = {da}{' (control)' if con else ''}: {np.round(f, 2).tolist()}, wrong and called identifiable {bad}")
    return ok, f"true fraction {x}: "+"; ".join(out)

# ==================== FLEX

def _tb(m, tz, d=0.):
    import equipoise as eq
    R = [(-1, 0, 0), (0, -1, 0), (0, 0, 0), (0, 1, 0), (1, 0, 0)]; o = np.zeros((m, m), complex)
    for i in range(m-1): o[i, i+1] = o[i+1, i] = -tz
    if d: o += np.diag([d, -d])
    return eq.WannierTightBinding(num_wann=m, r_vectors=np.array(R, dtype=np.int64), ndegen=np.ones(5, dtype=np.int64), h_r_meV=np.array([o if r == (0, 0, 0) else -np.eye(m, dtype=complex) for r in R]), orbital_site_indices=list(range(m)), orbital_labels=[f"o{i}" for i in range(m)])

@check("V19-8", "limit of separate layers: five and six layers with a hopping t_z = 0.02 t between them have the instability temperature of one layer (corrections of order t_z^2, 1 %), with the default settings of the gap solver; control: two layers")
def _():
    import equipoise as eq
    from equipoise.fluctuation_pairing import hubbard_kernel
    rng = _rng(8); U, n = _u(rng, 2.8, 3.1, 2), _u(rng, .84, .88, 2); f = lambda m, tz: eq.find_pairing_instability_temperature(_tb(m, tz), hubbard_kernel(list(range(m)), U), kT_min=.05, kT_max=.15, density=n*m, nk=4, target_eigenvalue=.32, n_freq_max=24, solver="flex"); one = f(1, 0.).approximation_instability_kT; ok = one is not None; out = [f"one layer {one}"]
    for m in (2, 5, 6): r = f(m, .02); x = r.approximation_instability_kT; ok &= x is not None and one is not None and abs(x/one-1) < .01; out.append(f"{m} layers{' (control)' if m == 2 else ''}: {r.status}, {x if x is None else round(x, 5)}")
    return ok, f"U = {U}, n = {n}, kT at which the eigenvalue is 0.32: "+"; ".join(out)

@check("V19-9", "definition: when pinning the occupations stops because n_freq is too small, the user is told so (warning, message in the result, or refusal ok); control: with enough frequencies the pinned occupations are the own non-interacting ones (Fermi functions on the same mesh)")
def _():
    from equipoise.fluctuation_flex_hf import run_flex_hartree_fock as f
    from equipoise.fluctuation_pairing import hubbard_kernel
    rng = _rng(9); d, tz, kT, n = _u(rng, .8, 1.2), .5, .05, 1.7; k = 2*np.pi*np.arange(6)/6; e = -2*(np.cos(k)[:, None]+np.cos(k)[None, :]).ravel(); E, v = np.linalg.eigh(np.array([[d, -tz], [-tz, -d]])); lo, hi = -20., 20.
    occ = lambda mu: np.array([sum(abs(v[i, b])**2*np.mean(1/(np.exp(np.clip((e+E[b]-mu)/kT, -600, 600))+1)) for b in range(2)) for i in range(2)])
    for _i in range(200): mid = (lo+hi)/2; lo, hi = (mid, hi) if 2*occ(mid).sum() < n else (lo, mid)
    own = occ(lo); run = lambda nf: _try(lambda: f(_tb(2, tz, d), hubbard_kernel([0, 1], 1.), kT=kT, density=n, nk=6, n_freq=nf, pin_orbital_occupations=True)); r, why, _c, _w = run(96); x = None if r is None else np.real(np.diag(r.density_matrix)); ok = r is not None and r.converged and float(np.max(abs(x-own))) < 1e-3; out = [f"96 frequencies (control): {why or np.round(x, 4).tolist()} (exact {np.round(own, 4).tolist()})"]
    r, why, clear, w = run(20); right = r is not None and r.converged and float(np.max(abs(np.real(np.diag(r.density_matrix))-own))) < 1e-3; told = clear or right or "n_freq" in w or "frequenc" in w or bool(getattr(r, "warnings", None)) or (r is not None and any(isinstance(z, str) for h in r.history for z in h.values())); ok &= told; out.append(f"20 frequencies: {why or f'converged = {r.converged} after {r.iterations} iteration'}, {'ok' if told else 'no reason given' if not r.converged else 'wrong occupations'}")
    return ok, "; ".join(out)

@check("V19-10", "own balance AB + 2 BC2 -> AB3 + 4 C: the container AB can react with the sample BC2, so has_reaction_product_data stays True when elemental A is added to the pool (nothing is taken away); control: a pool without any phase of A and B")
def _():
    from equipoise import ContainerMaterialSpec as M, SynthesisPhaseSpec as S, audit_container_compatibility as f
    rng = _rng(10); w = M("wall", {"A": 1, "B": 1}, 2000., 1800., 1800., formation_enthalpy_298_eV_per_fu=-_u(rng, .8, 1.2)); s = S("s", {"B": 1, "C": 2}, -_u(rng, 1., 1.5)); p = S("AB3", {"A": 1, "B": 3}, -_u(rng, .3, .6)); C, A = S("Cel", {"C": 1}, 0.), S("Ael", {"A": 1}, 0.); ok = True; out = []
    for nm, pool, want in (("AB3 and C", [s, p, C], True), ("AB3, C and A", [s, p, C, A], True), ("A, C, AB3", [A, C, p, s], True), ("C only (control)", [s, C], False)): r = f(w, "s", pool, 800., p_o2_bar=0., energy_convention="gibbs_formation_T"); ok &= r.has_reaction_product_data is want; out.append(f"{nm}: {r.status}, data {r.has_reaction_product_data}")
    return ok, "; ".join(out)

# ==================== guards for repairs of 11e34b2 and 612a1ec

_T = dict(equilibrium_temperature_K=1200., transformation_enthalpy_eV_per_atom=.15, interfacial_energy_eV_per_angstrom2=.012, atomic_volume_angstrom3=15., diffusion_activation_eV=1.6)

@check("V19-11", "closed formula (guard): the time to a small fraction x is t50 (-ln(1-x)/ln 2)^(1/n) down to x = 1e-18, and the nose does not depend on the order of the temperatures; reference t50 from the evaluated point, n = 4")
def _():
    from equipoise import compute_ttt_diagram as f
    from equipoise.ttt_kinetics import evaluate_cnt_jmak_point as g
    rng = _rng(11); T = [600., 700., 800., 900., 1000.]; h = _u(rng, .13, .17); k = dict(_T, transformation_enthalpy_eV_per_atom=h); ok = True; out = []
    for x in (.01, 1e-10, 1e-18): r = f(temperatures_K=T, onset_fraction=x, **k); own = g(temperature_K=r.nose_temperature_K, **k).time_to_50pct_s*(-math.log1p(-x)/math.log(2))**.25; ok &= abs(r.nose_time_s/own-1) < 1e-6; out.append(f"x = {x}: {r.nose_time_s:.4e} s (exact {own:.4e})")
    a = f(temperatures_K=T, onset_fraction=.01, **k).nose_temperature_K
    for o in ([4, 3, 2, 1, 0], [2, 0, 1, 3, 4], rng.permutation(5)): b = f(temperatures_K=[T[i] for i in o], onset_fraction=.01, **k).nose_temperature_K; ok &= abs(b-a) < .1; out.append(f"order {list(map(int, o))}: nose {b:.2f} K (ascending {a:.2f})")
    return ok, "; ".join(out)

@check("V19-12", "definition (guard): the potential of aerated water is -G(H2O)/2 - kT ln(10) pH - 0.35 V; a changed h2o_gibbs_eV moves the potential at which the washing window is evaluated")
def _():
    from equipoise import PourbaixSpeciesSpec as P, find_selective_leaching_window as W
    rng = _rng(12); ok = True; out = []; pool = [P("M", "solid", {"M": 1.}, -5.), P("Maq", "aqueous", {"M": 1.}, 9.), P("X", "solid", {"X": 1.}, 0.), P("Xaq", "aqueous", {"X": 1.}, -2., charge=1)]
    for G in (-2.4578, -_u(rng, 2.2, 2.35), -_u(rng, 2.6, 2.8)): r = W(pool, "M", "X", [3.], aqueous_activity_M=1., h2o_gibbs_eV=G); own = -G/2-KB*298.15*math.log(10)*3-.35; x = r.optimal_eh_V; ok &= x is not None and abs(x-own) < 2e-3; out.append(f"G = {G} eV: {x} V (exact {own:.4f})")
    return ok, "; ".join(out)

@check("V19-13", "definition (guard): amounts have no natural unit; Scheil steps with companion consumption and evaporation give the same fractions for a micromole melt, a mole melt and a megamole melt, the solid fraction is the crystallised part of the solutes of the start, and the balance of B holds (own sums)")
def _():
    from equipoise.melt_growth import SublatticePartitionSpec as P, simulate_scheil_gulliver_crystallization as f
    rng = _rng(13); a, b, d = _u(rng, .25, .35), _u(rng, .15, .25), _u(rng, .02, .05); v = {}
    for c in (1., 1e-6, 1e-12, 1e6):
        s = f(_melt(), P("AB", 1., ("A", "B"), {"A": "A", "B": "B"}, {"A": 0., "B": d}), {"A": a*c, "B": b*c, "F": c}, [1300., 1200., 1100.], [0., .15*c, .25*c], evaporated_solvent_moles_schedule={"F": [0., .2*c, .3*c], "B": [0., .01*c, .02*c]}, companion_liquid_consumption_per_fu={"F": .5}).steps[-1]; v[c] = (s.solid_fraction_of_solute, s.cumulative_site_fractions["A"], (s.cumulative_site_fractions["B"]*.25*c+s.melt_mole_fractions["B"]*s.remaining_liquid_moles+.02*c)/(b*c))
    ok = all(max(abs(p-q) for p, q in zip(v[c], v[1.])) < 1e-7 and abs(v[c][2]-1) < 1e-7 and abs(v[c][0]-.25/(a+b)) < 1e-7 for c in v); return ok, "; ".join(f"scale {c:g}: solid {x[0]:.6f} (exact {.25/(a+b):.6f}), A in it {x[1]:.6f}, balance of B {x[2]:.8f}" for c, x in v.items())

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
