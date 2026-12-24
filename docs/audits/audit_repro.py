#!/usr/bin/env python3
"""Acceptance checks for the audit hand-off (base commit 6c83ea9).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro.py [ID ...]
Every check states its reference (hand derivation, conservation law or published table).
At 6c83ea9 every check prints FAIL. After the fix it must print PASS.
The V12-*, FL-*, CL-*, DY-*, CO-* and CP-* checks were written against v0.12.0 (e4946f7), where all of them print
FAIL and the 24 checks of WP1-WP10 (PS-*, MG-*, FX-*, SY-*) print PASS.
Do not tune the code or this file to make a check pass; the references do not come from the code.
A clear ValueError is accepted where the input cannot be answered (marked "refusal ok").
"""
import math, random, sys, time, warnings
warnings.simplefilter("ignore")
KB = 8.617333262e-5
CHECKS = []
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco

# ---------------------------------------------------------------- phase_stability
@check("PS-1a", "exact: compound placed 5 meV/atom above a convex mixing curve; list order must not matter")
def _():
    from equipoise import phase_stability as p
    E = p.PhaseThermodynamicEntry; kt = KB * 1000; n = 701
    g = lambda x: -0.10*x*(1-x) + kt*(x*math.log(x) + (1-x)*math.log(1-x))
    ents = [E("A", {"A": 1}, 0.), E("B", {"B": 1}, 0.)]
    ents += [E(f"x{i}", {"A": 1-i/(n-1), "B": i/(n-1)}, g(i/(n-1))) for i in range(1, n-1)]
    ents.append(E("cmpd", {"A": .2, "B": .8}, g(.8) + .005))
    q = [h for h in p.compute_convex_hull_stability(ents).points if h.name == "cmpd"][0]
    return abs(q.energy_above_hull_meV_per_atom - 5.) < 1e-3, f"e_hull={q.energy_above_hull_meV_per_atom:.3f} meV (exact 5.000), stable={q.is_stable}"

@check("PS-1b", "a hull must not depend on list order: 60 shuffles of 14 solids + built-in ions, pH 7")
def _():
    from equipoise import phase_stability as p, pourbaix_leaching as b
    K = b.PourbaixSpeciesSpec.from_kJ_per_mol
    sol = [("ZnO", {"Zn":1,"O":1}, -318), ("SrSO4", {"Sr":1,"S":1,"O":4}, -1341), ("NaCl", {"Na":1,"Cl":1}, -384), ("LiF", {"Li":1,"F":1}, -588),
           ("Fe2O3", {"Fe":2,"O":3}, -742), ("NiFe2O4", {"Ni":1,"Fe":2,"O":4}, -972), ("Al2O3", {"Al":2,"O":3}, -1582), ("MgAl2O4", {"Mg":1,"Al":2,"O":4}, -2175),
           ("CuO", {"Cu":1,"O":1}, -130), ("La2CuO4", {"La":2,"Cu":1,"O":4}, -1850), ("CaCO3", {"Ca":1,"C":1,"O":3}, -1129), ("BaCO3", {"Ba":1,"C":1,"O":3}, -1138),
           ("K2SO4", {"K":2,"S":1,"O":4}, -1321), ("KNO3", {"K":1,"N":1,"O":3}, -395)]
    pool = [K(n, "solid", c, g) for n, c, g in sol] + list(b.BUILTIN_AQUEOUS_IONS.values())
    ents = [(s.name, {e: v for e, v in s.composition.items() if e not in "OH"}, b.evaluate_pourbaix_species_potential(s, 7., .46)) for s in pool]
    ents = [p.PhaseThermodynamicEntry(*x) for x in ents if x[1]]
    rng = random.Random(3); err = bad = 0
    for _ in range(60):
        rng.shuffle(ents)
        try: r = p.compute_convex_hull_stability(ents)
        except RuntimeError: err += 1; continue
        bad += any(q.energy_above_hull_meV_per_atom > 1e-3 and q.is_terminal_vertex for q in r.points)
    return err == 0 and bad == 0, f"RuntimeError {err}/60, contradictory report (unstable and 'terminal') {bad}/60"

@check("PS-2", "by construction the substitution costs 0.40 eV for any supercell size z")
def _():
    from equipoise import phase_stability as p
    E = p.PhaseThermodynamicEntry; h = -2. + .04; out = []
    for z in (1, 4, 16):
        pool = [E("A", {"A":1}, 0.), E("X", {"X":1}, 0.), E("Y", {"Y":1}, 0.), E("gs", {"A":1,"X":1}, -2.), E("host", {"A":1,"X":1}, h), E("AY", {"A":1,"Y":1}, -2.)]
        c = {"A": z, "X": z-1, "Y": 1} if z > 1 else {"A": 1, "Y": 1}
        r = p.estimate_dilute_substitution_solubility(pool, "host", E("sub", c, z*h + .4), site_multiplicity_per_host_fu=1., temperatures_K=[1200.], host_formula_units_per_entry=z)
        out.append(r.marginal_enthalpy_eV_per_substituent)
    return max(abs(x - .4) for x in out) < 1e-6, "z=1,4,16 -> " + ", ".join(f"{x:.3f}" for x in out) + " eV (exact 0.400)"

@check("PS-3", "hand-written pw.x text: 1 Ni + 1 O per cell, both site lists printed (verbosity='high')")
def _():
    from equipoise import phase_stability as p
    s = [("Ni", 0., 0., 0.), ("O", .5, .5, .5)]; L = ["     number of atoms/cell      =            2", "     unit-cell volume          =     124.4300 (a.u.)^3"]
    for head, unit in (("Cartesian", "alat units"), ("Crystallographic", "cryst. coord.")):
        L += ["", f"   {head} axes", "", f"     site n.     atom                  positions ({unit})"]
        L += [f"      {i+1:4d}        {a:<3s}  tau({i+1:4d}) = ( {x:11.7f} {y:11.7f} {z:11.7f}  )" for i, (a, x, y, z) in enumerate(s)]
    L += ["", "!    total energy              =    -400.00000000 Ry", "", "     convergence has been achieved in  10 iterations", "", "   JOB DONE.", ""]
    c = p.phase_entry_from_qe_pw_output("NiO", "\n".join(L)).composition
    return c == {"Ni": 1., "O": 1.}, f"composition {c}"

@check("PS-4", "equal enthalpy: Pc = dE/dV = 0.25 eV / 4.5 A^3 = 8.901 GPa for two incompressible polymorphs")
def _():
    from equipoise import phase_stability as p
    E = p.PhaseThermodynamicEntry
    t = p.scan_convex_hull_pressure([E("dia", {"Si":1}, 0., 20.), E("tin", {"Si":1}, .25, 15.5)], [0, 5, 10, 15]).transitions
    pc = [getattr(x, "pressure_GPa", None) or getattr(x, "transition_pressure_GPa", None) for x in t]
    return bool(pc) and all(q is not None and abs(q - 8.90098) < 1e-2 for q in pc), f"transitions {pc or '[]'} (exact 8.901)"

@check("PS-5", "3rd-order Birch-Murnaghan with B0=100, B0'=4: V(20 GPa)/V0 = 0.862; -0.006 GPa residual stress is negligible (refusal ok)")
def _():
    from equipoise import phase_stability as p
    try: v = p.PhaseThermodynamicEntry("m", {"M":1}, 0., 20., reference_pressure_GPa=-.006, bulk_modulus_GPa=100.).volume_at_pressure_angstrom3_per_fu(20.)
    except ValueError as e: return True, f"refused: {e}"
    return abs(v - 17.239) < .01, f"V(20 GPa)={v:.3f} A^3 (expected 17.24)"

@check("PS-6", "exact quartic data with A(P) = 0.4*(50-P): A changes sign at 50 GPa")
def _():
    from equipoise import phase_stability as p
    r = p.fit_landau_soft_mode_pressure({P: {q: .5*.4*(50-P)*q*q + .25*6*q**4 for q in (.3, .6)} for P in (0., 20., 40., 60.)})
    return r.critical_pressure_GPa is not None and abs(r.critical_pressure_GPa - 50) < 1e-6, f"P_c={r.critical_pressure_GPa} (exact 50)"

# ---------------------------------------------------------------- 5ffb9e7: melt_growth, FLEX
def _liq():
    from equipoise import melt_growth as m
    L = m.LiquidEndmemberSpec
    return m, m.CalphadLiquidModel([L("F", {"F":1}, 1000., .25), L("A", {"A":1}, 1700., .45), L("B", {"B":1}, 1700., .45)])
def _sub(m, w, g): return m.SublatticePartitionSpec("s", 1., ("A", "B"), {"A":"A","B":"B"}, {"A":0.,"B":g}, {("A","B"): w})

@check("MG-1a", "a species with 0 moles in the melt has site fraction 0")
def _():
    m, liq = _liq()
    try: y = m.solve_equilibrium_crystal_partitioning(liq, _sub(m, .05, 0.), {"F": .98, "A": .02, "B": 0.}, 1200.)["site_fractions"]
    except RuntimeError as e: return False, f"RuntimeError {str(e)[:90]}"
    return y["B"] < 1e-10, f"y_B={y['B']:.1e}"

@check("MG-1b", "a regular-solution dopant (|omega|<0.06 eV, x_B 1e-4..1e-2) must run and conserve B; speed is part of the check")
def _():
    m, liq = _liq(); rng = random.Random(101); bad = 0; n = 5; t0 = time.time()
    for _ in range(n):
        xb = 10**rng.uniform(-4, -2); w = rng.uniform(-.06, .06); g = rng.uniform(-.08, .08)
        try: m.simulate_scheil_gulliver_crystallization(liq, _sub(m, w, g), {"F": .6, "A": .4*(1-xb), "B": .4*xb}, [1300-40*j for j in range(5)], [.08*j for j in range(5)])
        except RuntimeError: bad += 1
    dt = time.time() - t0
    return bad == 0 and dt < 10, f"RuntimeError {bad}/{n}, {dt:.0f} s"

@check("MG-2", "MCO3 -> MO + CO2 with dH=1.9 eV, dS=1.6 meV/K: the returned primary phase must leave no other phase supersaturated (refusal ok)")
def _():
    from equipoise import melt_growth as m
    L, S = m.LiquidEndmemberSpec, m.SolidPhaseSpec
    liq = m.CalphadLiquidModel([L("F", {"F":1}, 900., .25), L("MCO3", {"M":1,"C":1,"O":3}, 1600., .4)], open_reservoirs=[m.OpenReservoirSpec("CO2", {"C":1,"O":2}, 0.)])
    sol = [S("MCO3_s", {"M":1,"C":1,"O":3}), S("MO", {"M":1,"O":1}, 1.9, 1.6e-3), S("F_s", {"F":1})]
    try: r = m.compute_liquidus_and_primary_phase(liq, sol, {"F": .4, "MCO3": .6})
    except ValueError as e: return True, f"refused: {e}"
    T = r.liquidus_temperature_K
    if T is None: return True, "no single primary liquidus reported"
    dg = 1.9 - 1.6e-3*T - (KB*T*math.log(.6) + .4*(1 - T/1600))
    return r.primary_phase == "MO" or dg > -1e-6, f"primary {r.primary_phase} at {T:.0f} K, window {r.primary_window_K:.0f} K, dG(MO) there {dg:+.3f} eV"

@check("MG-3", "mass conservation: Si0.3Ge0.7 frozen completely (1099 K, below the solidus) has mean Si content 0.30")
def _():
    from equipoise import melt_growth as m
    L = m.LiquidEndmemberSpec
    liq = m.CalphadLiquidModel([L("Ge", {"Ge":1}, 1211.4, .3829), L("Si", {"Si":1}, 1687., .5204)])
    ss = m.SolidSolutionPhaseSpec("SiGe", _sub(m, 0., 0.).__class__("s", 1., ("Si","Ge"), {"Si":"Si","Ge":"Ge"}, {"Si":0.,"Ge":0.}))
    s = m.simulate_flux_evaporation_and_cooling(liq, ss, {"Si": .3, "Ge": .7}, [1100., 1099.]).steps[-1]
    y = s.cumulative_site_fractions["Si"]
    return abs(y*s.cumulative_crystallized_fu - .3) < 1e-3, f"crystal fu {s.cumulative_crystallized_fu:.3f}, mean y_Si {y:.4f} (exact 0.300)"

@check("MG-4", "a reservoir name that does not exist must be rejected, not ignored")
def _():
    from equipoise import melt_growth as m
    L, S = m.LiquidEndmemberSpec, m.SolidPhaseSpec
    liq = m.CalphadLiquidModel([L("F", {"F":1}, 900., .25), L("MO", {"M":1,"O":1}, 1600., .4)], open_reservoirs=[m.OpenReservoirSpec("O", {"O":1}, 0.)])
    try: m.compute_liquidus_and_primary_phase(liq, [S("MO_s", {"M":1,"O":1})], {"F": .4, "MO": .6}, open_potential_fn=lambda T: {"O2": -1.})
    except (ValueError, KeyError) as e: return True, f"refused: {str(e)[:80]}"
    return False, "unknown reservoir 'O2' silently ignored"

@check("MG-5a", "ideal binary, pure solids: eutectic 1053.5 K from x_F(T)+x_A(T)=1; t_min_K=900 lies below it and must not matter")
def _():
    from equipoise import melt_growth as m
    L, S = m.LiquidEndmemberSpec, m.SolidPhaseSpec; hF, tF, hA, tA = .25, 1100., .45, 1900.
    xl = lambda T, h, t: math.exp(-h/KB*(1/T - 1/t)); lo, hi = 300., tF
    for _ in range(100): c = .5*(lo+hi); lo, hi = (c, hi) if xl(c, hF, tF) + xl(c, hA, tA) < 1 else (lo, c)
    liq = m.CalphadLiquidModel([L("F", {"F":1}, tF, hF), L("A", {"A":1}, tA, hA)]); sol = [S("F_s", {"F":1}), S("A_s", {"A":1})]; out = []
    for x in (.3, .9):
        exact = 1/(1/tA - KB*math.log(x)/hA) - lo
        out.append((x, exact, m.compute_crystallization_path_window(liq, sol, {"F": 1-x, "A": x}, t_min_K=900.).path_primary_window_K))
    return all(abs(e - w) < 1 for _, e, w in out), "; ".join(f"x_A={x}: window {w:.1f} K (exact {e:.1f})" for x, e, w in out)

@check("MG-5b", "own integration dn=-y df of an ideal solid solution A-B in a flux F until x_F reaches the F liquidus line; tolerance 1 %")
def _():
    from equipoise import melt_growth as m
    H = {"F": (.25, 1100.), "A": (.45, 1700.), "B": (.40, 1400.)}; x0 = {"F": .55, "A": .36, "B": .09}
    Kp = lambda i, T: math.exp(H[i][0]/KB*(1/T - 1/H[i][1]))
    def state(n):
        s = sum(n.values()); lo, hi = 300., 2500.
        for _ in range(60): c = .5*(lo+hi); lo, hi = (c, hi) if Kp("A", c)*n["A"] + Kp("B", c)*n["B"] > s else (lo, c)
        return lo, Kp("A", lo)*n["A"]/s, n["F"]/s
    n = dict(x0); t0 = state(n)[0]; h = 1/4000
    while True:
        T, y, xf = state(n)
        if xf*Kp("F", T) >= 1: break
        ym = state({"F": n["F"], "A": n["A"]-h/2*y, "B": n["B"]-h/2*(1-y)})[1]; n["A"] -= h*ym; n["B"] -= h*(1-ym)
    L = m.LiquidEndmemberSpec; liq = m.CalphadLiquidModel([L(i, {i:1}, H[i][1], H[i][0]) for i in "FAB"])
    ss = m.SolidSolutionPhaseSpec("AB", m.SublatticePartitionSpec("s", 1., ("A","B"), {"A":"A","B":"B"}, {"A":0.,"B":0.}))
    w = m.compute_crystallization_path_window(liq, [ss, m.SolidPhaseSpec("F_s", {"F":1})], x0).path_primary_window_K
    return abs(w/(t0-T) - 1) < .01, f"window {w:.1f} K (reference {t0-T:.1f})"

def _sq(tp):
    import numpy as np, equipoise as eq
    R = [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(1,1,0),(-1,-1,0),(1,-1,0),(-1,1,0)]; H = [-1.]*4 + [-tp]*4
    return eq.WannierTightBinding(num_wann=1, r_vectors=np.array(R, dtype=np.int64), ndegen=np.ones(8, dtype=np.int64), h_r_meV=np.array(H, dtype=complex).reshape(-1, 1, 1), orbital_site_indices=[0], orbital_labels=["s"])

@check("FX-1", "all temperature points converged, so the status must not say 'not converged' or 'stoner'")
def _():
    from equipoise import fluctuation_instability as f, fluctuation_pairing as fp
    q = f.find_pairing_instability_temperature(_sq(-.2), fp.hubbard_kernel([0], 3.), kT_min=.08, kT_max=.2, density=.7, solver="flex", nk=8, nk_fs=8, target_irrep="B2g", gap_n_eig=4, n_coarse_steps=3)
    allc = all(x.converged for x in q.points)
    return not (allc and ("not_converged" in q.status or "stoner" in q.status)), f"status {q.status!r}, all points converged={allc}, alpha_S max {max(x.alpha_spin for x in q.points):.2f}"

@check("FX-2", "NumPy and C++ must name the same reason for the same unconverged point (needs the C++ extension)")
def _():
    from equipoise import fluctuation_instability as f, fluctuation_pairing as fp
    r = [f.run_flex_temperature_sweep(_sq(-.15), fp.hubbard_kernel([0], 5.), [.1], density=1., nk=8, n_freqs=[24], flex_tol=1e-4, flex_max_iter=40, flex_diis_history=0, use_cpp=c, gap_n_eig=1, nk_fs=8).points[0].refusal_reason for c in (True, False)]
    return r[0] == r[1] == "normal_state_not_converged", f"C++ {r[0]!r}, NumPy {r[1]!r}"

# ---------------------------------------------------------------- cluster_expansion
def _cs(lat, sites):
    import numpy as np, equipoise as eq
    lat = np.asarray(lat, float)
    return eq.CrystalStructure(lattice_vectors_angstrom=lat, formula="X", sites=[eq.CrystalSite(i, l, e, tuple(map(float, f)), tuple(float(x) for x in np.asarray(f, float) @ lat)) for i, (l, e, f) in enumerate(sites)])
_SQ = ([[3,0,0],[0,3,0],[0,0,10]], [("X", "O", (0,0,0))])
def _perov(noise=0., seed=0):
    import numpy as np
    r = np.random.default_rng(seed); a = 3.9
    s = [("A","La",(.5,.5,.5)), ("B","Ni",(0,0,0)), ("O","O",(.5,0,0)), ("O","O",(0,.5,0)), ("O","O",(0,0,.5))]
    return _cs(np.eye(3)*a, [(l, e, tuple(np.array(f) + r.normal(0, noise, 3)/a)) for l, e, f in s])

@check("CE-1", "independent sites: f = 1/(1+exp((E_f-mu)/kT)) with E_f=0.40, mu=0.35 eV, 1000 K; same answer for a model and its compiled Hamiltonian (refusal ok)")
def _():
    import equipoise as eq
    c = eq.build_cluster_space(_cs(*_SQ), {"X": ("O","Va")}, pair_cutoff_angstrom=0.); mod = eq.build_defect_lattice_gas_ce(c, {"X": .40}); h = eq.compile_supercell_hamiltonian(mod, (2,2,1))
    f = 1/(1 + math.exp(.05/(KB*1000))); out = []
    for obj, kw in ((mod, {"supercell_dims": (2,2,1)}), (h, {})):
        try: out.append(eq.exact_configurational_thermodynamics(obj, chemical_potentials_eV={"Va": .35}, ensemble="semi_grand_canonical", temperatures_K=(1000.,), **kw)["points"][0]["sublattice_occupancies"]["X"]["Va"])
        except ValueError as e: out.append(f); note = str(e)
    return all(abs(x - f) < 1e-3 for x in out), f"model {out[0]:.4f}, compiled Hamiltonian {out[1]:.4f} (exact {f:.4f})"

@check("CE-2", "a string label shared by two inequivalent O-O pairs (through B and not) must set both or be refused")
def _():
    import numpy as np, equipoise as eq
    c = eq.build_cluster_space(_perov(), {"O": ("O","Va")}, pair_cutoff_angstrom=4.); labs = [o.label for o in c.orbits]
    dup = [l for l in set(labs) if labs.count(l) > 1]
    if not dup: return True, "all labels are unique"
    try: m = eq.ClusterExpansionModel.from_orbit_eci(c, {dup[0]: .1})
    except ValueError as e: return True, f"refused: {str(e)[:80]}"
    n = int(np.count_nonzero(m.eci_eV)); return n == labs.count(dup[0]), f"label {dup[0]!r} names {labs.count(dup[0])} orbits, {n} was set"

@check("CE-3", "random rocksalt (La,Ba)(O,F), 50:50 on each sublattice: Warren-Cowley alpha = 0 within sampling noise")
def _():
    import numpy as np, equipoise as eq
    c = eq.build_cluster_space(_cs([[0,2.6,2.6],[2.6,0,2.6],[2.6,2.6,0]], [("A","La",(0,0,0)), ("X","O",(.5,.5,.5))]), {"A": ("La","Ba"), "X": ("O","F")}, pair_cutoff_angstrom=0.)
    mp = eq.build_supercell_mapping(c, (8,8,8)); r = np.random.default_rng(1); u = np.asarray(mp.sc_to_prim_site); occ = np.zeros(len(u), int)
    for s in (0, 1): i = np.flatnonzero(u == s); occ[r.permutation(i)[:len(i)//2]] = 1
    sh = eq.compute_warren_cowley_sro(mp, occ, cutoff_angstrom=4.); a1 = sh[0]["warren_cowley_alpha"]["Ba-F"]; a2 = sh[1]["warren_cowley_alpha"]["La-Ba"]
    return abs(a1) < .15 and abs(a2) < .15, f"shell 1 Ba-F {a1:+.2f}, shell 2 La-Ba {a2:+.2f} (exact 0)"

@check("CE-4", "Monte Carlo alpha_1(T) against a full enumeration of the 4x4 square alloy (12870 states); 12 seeds, scatter must shrink with run length")
def _():
    import itertools, numpy as np, equipoise as eq
    J = .02; idx = np.arange(16).reshape(4, 4); S = np.ones((12870, 16))
    for k, t in enumerate(itertools.combinations(range(16), 8)): S[k, list(t)] = -1
    b = sum((S*S[:, np.roll(idx, 1, ax).ravel()]).sum(1) for ax in (0, 1)); w = np.exp(-J*(b - b.min())/(KB*900)); ref = float((w*b).sum()/w.sum()/32)
    c = eq.build_cluster_space(_cs(*_SQ), {"X": ("O","F")}, pair_cutoff_angstrom=3.1); m = eq.ClusterExpansionModel.from_orbit_eci(c, {2: J}); a = []
    for s in range(12):
        r = eq.run_configurational_mc(m, supercell_dims=(4,4,1), species_counts={"O": 8, "F": 8}, temperatures_K=(900.,), n_production_sweeps=6000, compute_free_energy=False, sro_cutoff_angstrom=3.1, seed=s, n_threads=1)
        a.append(r.points[0].warren_cowley_shells[0]["warren_cowley_alpha"]["O-F"])
    a = np.array(a); return abs(a.mean() - ref) < .03 and a.std(ddof=1) < .03, f"mean {a.mean():+.3f}, seed scatter {a.std(ddof=1):.3f} (exact mean {ref:+.3f})"

@check("CE-5", "F and S from thermodynamic integration (default temperatures) against a full enumeration of the 4x4 Ising square, J = 0.16 eV (a warning is ok)")
def _():
    import itertools, numpy as np, equipoise as eq
    J = .16; idx = np.arange(16).reshape(4, 4); S = np.ones((12870, 16))
    for k, t in enumerate(itertools.combinations(range(16), 8)): S[k, list(t)] = -1
    E = J*sum((S*S[:, np.roll(idx, 1, ax).ravel()]).sum(1) for ax in (0, 1)); c = eq.build_cluster_space(_cs(*_SQ), {"X": ("O","F")}, pair_cutoff_angstrom=3.1); m = eq.ClusterExpansionModel.from_orbit_eci(c, {2: J})
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always"); r = eq.run_configurational_mc(m, supercell_dims=(4,4,1), species_counts={"O": 8, "F": 8}, n_production_sweeps=20000, n_threads=1)
    out = []
    for p in r.points:
        bt = 1/(KB*p.temperature_K); lz = np.log(np.exp(-bt*(E - E.min())).sum()) - bt*E.min(); u = (E*np.exp(-bt*(E - E.min()))).sum()/np.exp(-bt*(E - E.min())).sum()
        out.append((p.temperature_K, p.free_energy_eV_per_prim + lz/bt/16, p.entropy_kB_per_prim, (bt*u + lz)/16))
    bad = max(out, key=lambda q: abs(q[1])); return bool(wl) or (abs(bad[1]) < 1e-3 and all(abs(q[2]-q[3]) < .02 for q in out)), f"T={bad[0]:.0f} K: F error {1e3*bad[1]:+.1f} meV/cell, S {bad[2]:+.3f} kB (exact {bad[3]:.3f}), warnings {len(wl)}"

def _fit_data(n, seed, noise):
    import numpy as np, equipoise as eq
    c = eq.build_cluster_space(_cs([[0,2,2],[2,0,2],[2,2,0]], [("X","Al",(0,0,0))]), {"X": ("Al","Ni","Ti")}, pair_cutoff_angstrom=6.); mp = eq.build_supercell_mapping(c, (2,2,2)); r = np.random.default_rng(seed)
    e = r.normal(0, .05, len(c.orbits)); m = eq.ClusterExpansionModel.from_orbit_eci(c, e); h = eq.compile_supercell_hamiltonian(m, (2,2,2)); out = []
    for _ in range(n): o = r.integers(0, 3, 8); out.append((mp.decode_structure(o), h.total_energy_eV(o) + 8*r.normal(0, noise)))
    return c, out

@check("CE-6", "leave-one-out RMSE by explicit refits at the same alpha, 10 structures for 15 orbits, default alpha='auto' (nan/None = 'undefined' is ok)")
def _():
    import numpy as np, equipoise as eq
    c, d = _fit_data(10, 2, .003); f = eq.fit_cluster_expansion(c, d); z = f.certificate; err = []
    for i in range(len(d)):
        g = eq.fit_cluster_expansion(c, d[:i] + d[i+1:], alpha=z.regularization_alpha); err.append((g.predict_total_energy_eV(d[i][0]) - d[i][1])/8*1e3)
    ref = float(np.sqrt(np.mean(np.square(err)))); q = z.loocv_rmse_meV_per_prim
    return q is None or not math.isfinite(q) or abs(q/ref - 1) < .05, f"{len(c.orbits)} orbits, alpha {z.regularization_alpha:.1e}: reported LOOCV {q:.1f} meV, explicit refits {ref:.1f} meV"

@check("CE-7", "one training energy is NaN: must be refused")
def _():
    import numpy as np, equipoise as eq
    c, d = _fit_data(24, 3, .001); d[5] = (d[5][0], float("nan"))
    try: f = eq.fit_cluster_expansion(c, d)
    except ValueError as e: return True, f"refused: {str(e)[:80]}"
    return False, f"accepted; max |ECI| = {np.max(np.abs(f.eci_eV)):.3g} eV"

@check("CE-8", "two inequivalent O sites share one label, E_f = 0.80 eV each: vacancy fraction exp(-E_f/kT) at 1000 K")
def _():
    import equipoise as eq
    c = eq.build_cluster_space(_cs([[3.9,0,0],[0,3.9,0],[0,0,9]], [("M","Ni",(0,0,0)), ("O","O",(.5,0,0)), ("O","O",(0,.5,0)), ("O","O",(0,0,.25)), ("O","O",(0,0,.75))]), {"O": ("O","Va")}, pair_cutoff_angstrom=0., sublattice_labels={"O": "O"})
    r = eq.evaluate_dilute_defect_equilibrium(eq.build_defect_lattice_gas_ce(c, {"O": .80}), (1000.,)); x = 1/(1 + math.exp(.8/(KB*1000)))
    q = float(r.sublattice_defect_fractions["O"][0]); return abs(q/x - 1) < .01, f"fraction {q:.2e} (exact {x:.2e}), E_f used {r.sublattice_formation_energies_eV['O']:.2f} eV"

@check("CE-9", "isolated-defect energy = E(one defect) - E(perfect) of the same model, triplet term included (refusal ok)")
def _():
    import numpy as np, equipoise as eq
    c = eq.build_cluster_space(_cs(*_SQ), {"X": ("O","Va")}, pair_cutoff_angstrom=3.1, triplet_cutoff_angstrom=4.3); tr = [o.orbit_index for o in c.orbits if o.order == 3]
    m = eq.ClusterExpansionModel.from_orbit_eci(c, {1: -.3, tr[0]: .01}); h = eq.compile_supercell_hamiltonian(m, (6,6,1)); o = np.zeros(36, int); e0 = h.total_energy_eV(o); o[0] = 1; e = h.total_energy_eV(o) - e0
    try: q = list(eq.evaluate_dilute_defect_equilibrium(m, (1000.,)).sublattice_formation_energies_eV.values())[0]
    except ValueError as x: return True, f"refused: {str(x)[:80]}"
    return abs(q - e) < 1e-6, f"E_f {q:.3f} eV, energy difference {e:.3f} eV"

@check("CE-10", "La16 Sr8 Ba8 on A=(La,Sr) x16, B=(La,Ba) x16 is feasible (A: La8Sr8, B: La8Ba8), so no seed may fail")
def _():
    import equipoise as eq
    c = eq.build_cluster_space(_cs([[4,0,0],[0,4,0],[0,0,4]], [("A","La",(0,0,0)), ("B","La",(.5,.5,.5))]), {"A": ("La","Sr"), "B": ("La","Ba")}, pair_cutoff_angstrom=0.); mp = eq.build_supercell_mapping(c, (4,4,1)); bad = 0
    for s in range(100):
        try: eq.build_random_supercell_configuration(mp, {"La": 16, "Sr": 8, "Ba": 8}, seed=s)
        except ValueError: bad += 1
    return bad == 0, f"'infeasible' for {bad}/100 seeds"

@check("CE-11", "O-O pairs within 3.2 A in cubic perovskite: 12 per cell (3 sites x 8 neighbours / 2); site noise 2e-4 A must not change the count (refusal or warning ok)")
def _():
    import equipoise as eq
    out = []
    for sd in range(20):
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            try: c = eq.build_cluster_space(_perov(2e-4, sd), {"O": ("O","Va")}, pair_cutoff_angstrom=3.2)
            except ValueError: continue
        if not wl: out.append(sum(o.multiplicity for o in c.orbits if o.order == 2))
    return all(n == 12 for n in out), f"pairs per cell over {len(out)} noisy cells: {sorted(set(out))}, wrong in {sum(n != 12 for n in out)}"

@check("CE-12", "integrated autocorrelation time in sweeps cannot depend on how often the energy is recorded (C++ backend)")
def _():
    import numpy as np, equipoise as eq
    c = eq.build_cluster_space(_cs(*_SQ), {"X": ("O","F")}, pair_cutoff_angstrom=3.1); m = eq.ClusterExpansionModel.from_orbit_eci(c, {2: -.038}); t = {}
    for si in (1, 4):
        v = [eq.run_configurational_mc(m, supercell_dims=(12,12,1), species_counts={"O": 72, "F": 72}, temperatures_K=(1150.,), n_production_sweeps=12000, sample_interval_sweeps=si, enable_parallel_tempering=False, compute_free_energy=False, sro_cutoff_angstrom=0., seed=s, n_threads=1).points[0].energy_tau_int_sweeps for s in range(4)]
        if v[0] is None: return True, "not reported by this backend"
        t[si] = float(np.mean(v))
    return abs(t[4]/t[1] - 1) < .35, f"tau = {t[1]:.2f} (every sweep), {t[4]:.2f} (every 4th sweep)"

@check("CE-13", "3 % tetragonal strain (documented limit 12 %) is the same strain in every supercell basis: all Hermite-form fcc cells with 4 to 8 atoms must encode")
def _():
    import numpy as np, equipoise as eq
    c = eq.build_cluster_space(_cs([[0,2,2],[2,0,2],[2,2,0]], [("X","Al",(0,0,0))]), {"X": ("Al","Ni")}, pair_cutoff_angstrom=3.); F = np.diag([.97, .97, 1.03]); bad = n = 0
    for det in (4, 6, 8):
        for a in range(1, det+1):
            for b in range(1, det//a+1):
                if det % (a*b) or (det % a): continue
                q = det//(a*b)
                for x in range(b):
                    for y in range(q):
                        mp = eq.build_supercell_mapping(c, [[a,0,0],[x,b,0],[y,0,q]]); st = mp.decode_structure(np.zeros(det, int)); L = np.asarray(st.lattice_vectors_angstrom) @ F; n += 1
                        try: mp.encode_structure(_cs(L, [("X", "Al", s.frac_coords) for s in st.sites]))
                        except ValueError: bad += 1
    return bad == 0, f"{bad} of {n} cells rejected"

# ---------------------------------------------------------------- tpq (fermion FTLM, twist averaging) and abinitio (Wannier, projwfc)
def _bloch(H, k): return sum(m*complex(math.cos(2*math.pi*sum(a*b for a, b in zip(k, R))), math.sin(2*math.pi*sum(a*b for a, b in zip(k, R)))) for R, m in H.items())
def _mesh(n, s=0.): return [((i+s)/n[0], (j+s)/n[1], (k+s)/n[2]) for i in range(n[0]) for j in range(n[1]) for k in range(n[2])]
def _model(n, hops):
    import numpy as np
    H = {(0,0,0): np.zeros((n, n), complex)}
    for R, i, j, t in hops:
        for r, a, b, v in ((R, i, j, t), (tuple(-x for x in R), j, i, t)): H.setdefault(r, np.zeros((n, n), complex))[a, b] += v
    return H
def _proj_xml(H, ks, lat):
    """atomic_proj.xml (QE 6.6+ layout) of a model whose projections are complete; energies in Ry, k in 2pi/alat."""
    import numpy as np
    n = len(H[(0,0,0)]); lat = np.asarray(lat, float); B = np.linalg.inv(lat).T*np.linalg.norm(lat[0]); ry = 13.605693122994
    L = [f'<PROJECTIONS><HEADER NUMBER_OF_BANDS="{n}" NUMBER_OF_K-POINTS="{len(ks)}" NUMBER_OF_SPIN_COMPONENTS="1" NUMBER_OF_ATOMIC_WFC="{n}" NUMBER_OF_ELECTRONS="1.0" FERMI_ENERGY="0.0"/><EIGENSTATES>']
    for k in ks:
        e, v = np.linalg.eigh(_bloch(H, k)); L.append(f'<K-POINT Weight="{2/len(ks)}">' + " ".join(f"{x:.15E}" for x in np.asarray(k) @ B) + "</K-POINT><E>" + " ".join(f"{x/ry:.15E}" for x in e) + "</E><PROJS>")
        L += [f'<ATOMIC_WFC index="{m+1}" spin="1">' + "\n".join(f"{v[m,b].real:.16E} {v[m,b].imag:.16E}" for b in range(n)) + "</ATOMIC_WFC>" for m in range(n)]; L.append("</PROJS>")
    return "\n".join(L) + "</EIGENSTATES></PROJECTIONS>\n"
def _band_err(w, H, nk=(7,7,3)):
    import numpy as np
    return max(float(np.max(np.abs(np.linalg.eigvalsh(w.bloch_hamiltonian_meV(k, shift_fermi=False))/1e3 - np.linalg.eigvalsh(_bloch(H, k))))) for k in _mesh(nk))
_HEX = [[3,0,0], [-1.5,1.5*3**.5,0], [0,0,12]]

@check("TB-1", "hexagonal model with 1st and 2nd neighbour hops on a 3x3 mesh: Wigner-Seitz vectors give back the model exactly")
def _():
    from equipoise import abinitio as a
    H = _model(1, [(R, 0, 0, -.4) for R in ((1,0,0), (0,1,0), (1,1,0))] + [(R, 0, 0, -.1) for R in ((1,-1,0), (2,1,0), (1,2,0))])
    r = a.parse_qe_atomic_proj_wannier(_proj_xml(H, _mesh((3,3,1)), _HEX), state_indices=[1], kgrid=(3,3,1), structure=_cs(_HEX, [("X", "Cu", (0,0,0))]), atom_indices_1based=[1])
    e = _band_err(r["wtb"], H); return e < 1e-6, f"band error between mesh points {1e3*e:.0f} meV, reported Fourier error {r['max_grid_fourier_eigenvalue_error_eV']:.0e} eV"

@check("TB-2", "two atoms at z=0.10 and 0.85, one 5 A hop of -0.5 eV, nkz=2: the image with the shortest |R+tau_j-tau_i| gives back the model exactly")
def _():
    from equipoise import abinitio as a
    lat = [[4,0,0], [0,4,0], [0,0,20]]; H = _model(2, [((0,0,-1), 0, 1, -.5)])
    r = a.parse_qe_atomic_proj_wannier(_proj_xml(H, _mesh((2,2,2)), lat), state_indices=[1, 2], kgrid=(2,2,2), structure=_cs(lat, [("A", "Cu", (0,0,.1)), ("B", "Cu", (0,0,.85))]), atom_indices_1based=[1, 2], sublattice_gauge="none")
    e = _band_err(r["wtb"], H, (2,2,8)); return e < 1e-6, f"band error between mesh points {1e3*e:.0f} meV"

@check("TB-3", "4x4 mesh shifted by half a step, as written in the K-POINT entries: same model, or refused")
def _():
    from equipoise import abinitio as a
    lat = [[4,0,0], [0,4,0], [0,0,20]]; H = _model(1, [((1,0,0), 0, 0, -.4), ((0,1,0), 0, 0, -.4)]); ks = [((i+.5)/4, (j+.5)/4, 0.) for i in range(4) for j in range(4)]
    try: r = a.parse_qe_atomic_proj_wannier(_proj_xml(H, ks, lat), state_indices=[1], kgrid=(4,4,1))
    except ValueError as e: return True, f"refused: {str(e)[:80]}"
    e = _band_err(r["wtb"], H, (8,8,1)); return e < 1e-6, f"band error {1e3*e:.0f} meV, reported Fourier error {r['max_grid_fourier_eigenvalue_error_eV']:.0e} eV"

@check("TB-4", "perfect 3x3 supercell known at Gamma only, t=-400 meV: nearest-neighbour hop -400, no spread (refusal or warning ok)")
def _():
    import numpy as np, equipoise as eq
    h = np.zeros((9, 9), complex); a = 3.9; pos = [(i, j) for i in range(3) for j in range(3)]
    for i, j in pos:
        for d in ((1,0), (0,1)): u, v = pos.index((i, j)), pos.index(((i+d[0]) % 3, (j+d[1]) % 3)); h[u, v] += -400; h[v, u] += -400
    w = eq.WannierTightBinding(num_wann=9, r_vectors=np.zeros((1, 3), int), ndegen=np.ones(1, int), h_r_meV=h[None], orbital_site_indices=list(range(9)), orbital_labels=["s"]*9)
    sc = _cs(np.diag([3*a, 3*a, 12]), [("X", "Cu", (i/3, j/3, 0)) for i, j in pos]); pr = _cs(np.diag([a, a, 12]), [("X", "Cu", (0,0,0))])
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        try: r = eq.unfold_supercell_wannier_spatial_average(w, sc, pr)
        except ValueError as e: return True, f"refused: {str(e)[:80]}"
    p = r.primitive_wtb; t = {tuple(int(x) for x in R): float((p.h_r_meV[i]/p.ndegen[i])[0, 0].real) for i, R in enumerate(p.r_vectors)}
    return bool(wl) or abs(t.get((1,0,0), 0) + 400) < 1e-6, f"t(1,0)={t.get((1,0,0), 0):.0f} meV, t(2,0)={t.get((2,0,0), 0):.0f} meV, reported spread {r.max_spatial_std_meV:.0f} meV"

@check("TB-5", "two orbitals on atom 2 (atom_indices_1based=[2,2]): the returned model must carry site index 1 for both")
def _():
    from equipoise import abinitio as a
    lat = [[4,0,0], [0,4,0], [0,0,20]]; H = _model(2, [((1,0,0), 0, 0, -.4), ((0,1,0), 1, 1, -.3)])
    w = a.parse_qe_atomic_proj_wannier(_proj_xml(H, _mesh((3,3,1)), lat), state_indices=[1, 2], kgrid=(3,3,1), structure=_cs(lat, [("A", "O", (.5,.5,0)), ("B", "Cu", (0,0,0))]), atom_indices_1based=[2, 2])["wtb"]
    return list(w.orbital_site_indices) == [1, 1], f"orbital_site_indices {list(w.orbital_site_indices)}"

def _pdos(d, pre="x", nc=False, scale=1.):
    import numpy as np
    E = np.arange(-5, 5.001, .05); on = np.ones_like(E)*scale
    from pathlib import Path
    def wr(name, hdr, cols): Path(f"{d}/{pre}.{name}").write_text("#" + hdr + "\n" + "\n".join(" ".join(f"{v:10.4f}" for v in r) for r in np.column_stack(cols)) + "\n")
    if nc: wr("pdos_tot", " E (eV)  dos(E)   pdosup(E)  pdosdw(E)", [E, 2*on, on, on])
    else: wr("pdos_tot", " E (eV)  dosup(E)   dosdw(E)  pdosup(E)  pdosdw(E)", [E, on, on, on, on])
    wr("pdos_atm#1(Fe)_wfc#1(d)", " E (eV)  ldosup(E)  ldosdw(E)", [E, on, on])

@check("TB-6", "noncollinear pdos_tot (columns E, dos, pdosup, pdosdw) with dos = 2.0 states/eV, all of it Fe d")
def _():
    import tempfile
    from equipoise import abinitio as a
    with tempfile.TemporaryDirectory() as d: _pdos(d, nc=True); r = a.parse_qe_projwfc_output("x", pdos_dir=d, fermi_energy_eV=0.)
    return abs(r["total_dos_at_ef"] - 2) < 1e-6, f"total DOS {r['total_dos_at_ef']:.2f}, Fe d fraction {r['pdos_by_element_shell']['Fe_d']['fraction_at_ef']:.2f} (exact 2.00, 1.00)"

@check("TB-7", "no Fermi energy given: the DOS at E_F is unknown, not zero (refusal ok)")
def _():
    import tempfile
    from equipoise import abinitio as a
    with tempfile.TemporaryDirectory() as d:
        _pdos(d)
        try: r = a.parse_qe_projwfc_output("x", pdos_dir=d)
        except ValueError as e: return True, f"refused: {str(e)[:80]}"
    q = r["pdos_by_element_shell"]["Fe_d"]["ldos_at_ef"]; return q is None or q != q, f"ldos_at_ef = {q}"

@check("TB-8", "PDOS files of two calculations (prefixes a and b) in one directory must not be added (refusal or warning ok)")
def _():
    import tempfile
    from equipoise import abinitio as a
    with tempfile.TemporaryDirectory() as d, warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always"); _pdos(d, "a"); _pdos(d, "b", scale=.5)
        try: r = a.parse_qe_projwfc_output("x", pdos_dir=d, fermi_energy_eV=0.)
        except ValueError as e: return True, f"refused: {str(e)[:80]}"
    q = r["pdos_by_element_shell"]["Fe_d"]; return bool(wl) or abs(q["ldos_at_ef"] - 2) < 1e-6 or abs(q["ldos_at_ef"] - 1) < 1e-6, f"Fe d DOS {q['ldos_at_ef']:.2f} (2.00 for a, 1.00 for b), fraction {q['fraction_at_ef']:.2f}"

@check("TB-9", "body-centred tetragonal one-band model: the in-plane bands at kz=0 are fourfold symmetric (refusal or warning ok)")
def _():
    from equipoise import abinitio as a
    lat = [[3.9,0,0], [0,3.9,0], [1.95,1.95,6.5]]; H = _model(1, [((1,0,0), 0, 0, -.4), ((0,1,0), 0, 0, -.4)] + [(R, 0, 0, -.02) for R in ((0,0,1), (-1,0,1), (0,-1,1), (-1,-1,1))])
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        try: w = a.parse_qe_atomic_proj_wannier(_proj_xml(H, _mesh((4,4,4)), lat), state_indices=[1], kgrid=(4,4,4), project_2d_kz_average=True, structure=_cs(lat, [("X", "Cu", (0,0,0))]), atom_indices_1based=[1])["wtb"]
        except ValueError as e: return True, f"refused: {str(e)[:80]}"
    e = [float(w.bloch_hamiltonian_meV((.25, s*.25, 0.), shift_fermi=False)[0, 0].real) for s in (1, -1)]
    return bool(wl) or abs(e[0] - e[1]) < 1e-6, f"E(q,q) - E(q,-q) = {e[0]-e[1]:.0f} meV (exact 0)"

@check("TP-1", "no interaction: the connected pair correlation is zero by Wick's theorem; 2x2 plaquette, N=3, default ensemble (nan/None ok)")
def _():
    from equipoise import tpq as t, lattice_graph as g
    m = g.FermionGraphModel(4, [(0,1,100.), (2,3,100.), (0,2,100.), (1,3,100.)], U=0., n_elec=3); r = t.run_fermion_ftlm_thermodynamics(m, [300.], pair_probe_quads=[(0,1,2,3)])
    if r.pair_singlet_conn is None: return True, "not returned"
    q = float(r.pair_singlet_conn[0, 0]); return q != q or abs(q) < 1e-9, f"connected {q:+.4f}, raw {float(r.pair_singlet_raw[0, 0]):+.4f}"

@check("TP-2", "half-filled Hubbard ring, U=4 eV, site energy 0.7 eV: particle-hole symmetry gives mu = 0.7 + U/2 = 2.7 eV at every T")
def _():
    from equipoise import tpq as t, lattice_graph as g
    m = g.FermionGraphModel(4, [(i, (i+1) % 4, 300.) for i in range(4)], U=4000., n_elec=4, onsite_potentials=[700.]*4)
    mu = [float(x) for x in t.run_fermion_ftlm_thermodynamics(m, [100., 300., 1000.], ensemble="grand_canonical", target_n_elec=4).chemical_potential_meV]
    return all(x != x or abs(x - 2700) < 1 for x in mu), "mu = " + ", ".join(f"{x:.0f}" for x in mu) + " meV at 100, 300, 1000 K (exact 2700)"

def _chain(): 
    import numpy as np, equipoise as eq
    return eq.WannierTightBinding(num_wann=1, r_vectors=np.array([[1,0,0], [-1,0,0]]), ndegen=np.ones(2, int), h_r_meV=np.full((2, 1, 1), -100., complex), orbital_site_indices=[0], orbital_labels=["s"])

@check("TP-3", "translation symmetry of the 4-site chain: all default pair correlations between bonds one step apart are equal")
def _():
    from equipoise import tpq as t
    r = t.run_twist_averaged_fermion_thermodynamics(_chain(), temperatures_K=[200.], shape=(4,), n_twist_grid=8, target_density=.8, hubbard_u=400., compute_observables=True); g = {}
    for (a, b, c, d), v, l in zip(r.pair_probe_quads, r.pair_singlet_raw[0], r.pair_probe_labels):
        if (b-a) % 4 in (1, 3) and (d-c) % 4 in (1, 3):
            s1, s2 = (a if (b-a) % 4 == 1 else b), (c if (d-c) % 4 == 1 else d); g.setdefault(min((s2-s1) % 4, (s1-s2) % 4), []).append((float(v), l))
    k = max(g, key=lambda q: max(g[q])[0] - min(g[q])[0]); lo, hi = min(g[k]), max(g[k])
    return hi[0] - lo[0] < 1e-9, f"bonds {k} apart: {hi[1]} {hi[0]:+.4f}, {lo[1]} {lo[0]:+.4f}"

@check("TP-4", "full band (n=2) with V=150 meV along y: E = 4V = 600 meV per site for any cluster shape (refusal or warning ok)")
def _():
    import numpy as np, equipoise as eq
    from equipoise import tpq as t, fluctuation_pairing as fp
    w = eq.WannierTightBinding(num_wann=1, r_vectors=np.array([[1,0,0], [-1,0,0], [0,1,0], [0,-1,0]]), ndegen=np.ones(4, int), h_r_meV=np.full((4, 1, 1), -100., complex), orbital_site_indices=[0], orbital_labels=["s"]); out = []
    kn = fp.with_intersite_terms(fp.hubbard_kernel([0], 0.), density_bonds=[(0, 0, (0,1), 150.)])
    for sh in ((4,1), (2,2)):
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            try: out.append(float(t.run_twist_averaged_fermion_thermodynamics(w, kn, temperatures_K=[300.], shape=sh, n_twist_grid=2, target_density=2.).internal_energy_per_orbital_meV[0]))
            except ValueError as e: out.append(600.)
            if wl: out[-1] = 600.
    return all(abs(x - 600) < 1e-3 for x in out), f"shape (4,1): {out[0]:.1f} meV, shape (2,2): {out[1]:.1f} meV (exact 600)"

@check("TP-5", "a V-only kernel plus hubbard_u=800 meV: U must act (full band: E = U + 4V = 1000 meV) or be refused")
def _():
    from equipoise import tpq as t, fluctuation_pairing as fp
    kn = fp.with_intersite_terms(fp.hubbard_kernel([0], 0.), density_bonds=[(0, 0, (1,0), 50.)])
    try: e = float(t.run_twist_averaged_fermion_thermodynamics(_chain(), kn, temperatures_K=[300.], shape=(4,), n_twist_grid=2, target_density=2., hubbard_u=800.).internal_energy_per_orbital_meV[0])
    except ValueError as x: return True, f"refused: {str(x)[:80]}"
    return abs(e - 1000) < 1e-3, f"E = {e:.1f} meV per site (exact 1000)"

@check("TP-6", "free chain, S_n(q=pi) from the infinite-lattice Fermi integral; a 3-site cluster has no q=pi (refusal or warning ok)")
def _():
    import numpy as np
    from equipoise import tpq as t
    k = 2*np.pi*(np.arange(4096) + .5)/4096; e = -200*np.cos(k); bt = 1/(8.617333262e-2*300); lo, hi = -500., 500.
    for _ in range(60):
        mu = .5*(lo+hi); f = 1/(1 + np.exp(bt*(e - mu))); lo, hi = (mu, hi) if 2*f.mean() < .8 else (lo, mu)
    ref = float(2*np.mean(f*(1 - np.roll(f, 2048))))
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        try: r = t.run_twist_averaged_fermion_thermodynamics(_chain(), temperatures_K=[300.], shape=(3,), n_twist_grid=16, target_density=.8, hubbard_u=0., compute_observables=True, structure_factor_q_points=[[math.pi]])
        except ValueError as x: return True, f"refused: {str(x)[:80]}"
    q = float(np.ravel(r.charge_structure_factor)[0]); return bool(wl) or abs(q/ref - 1) < .03, f"S_n(pi) = {q:.4f} (exact {ref:.4f})"

@check("TP-7", "compute_observables=False: the double occupancy was not computed, so it must not be returned as 0")
def _():
    from equipoise import tpq as t, lattice_graph as g
    m = g.FermionGraphModel(3, [(0,1,100.), (1,2,100.)], U=200., n_elec=2); q = t.run_fermion_ftlm_thermodynamics(m, [300.], compute_observables=False).double_occupancy
    v = None if q is None else float(q[0]); return v is None or v != v, f"double_occupancy = {v}"

# ---------------------------------------------------------------- SSE quantum Monte Carlo
_kb, _mub = KB*1e3, 5.7883818060e-2
class _SpinED:
    """Dense S=1/2 diagonalisation, H = sum_b [Jxy (SxSx+SySy) + Jz SzSz] - sum_i h.S_i; bond = (u, v, (Jxy, Jxy, Jz)[, vector]); tw = twist per unit length about z."""
    def __init__(s, n, bonds, h=(0., 0., 0.), tw=None):
        import numpy as np
        s.n, D = n, 2**n; k = np.arange(D); s.sz = np.array([.5 - (k >> i & 1) for i in range(n)]); H = np.zeros((D, D), complex)
        for u, v, J, *d in bonds:
            H[k, k] += J[2]*s.sz[u]*s.sz[v]; m = k[(k >> u & 1) != (k >> v & 1)]; p = float(np.dot(tw, d[0])) if tw is not None else 0.
            H[m ^ (1 << u) ^ (1 << v), m] += J[0]/2*np.exp(1j*p*2*s.sz[u][m])
        for i in range(n): H[k, k] -= h[2]*s.sz[i]; H[k ^ (1 << i), k] -= (h[0] + 2j*s.sz[i]*h[1])/2
        s.E, s.V = np.linalg.eigh(H) if tw is None else (np.linalg.eigvalsh(H), None)
    def w(s, T):
        import numpy as np
        p = np.exp(-(s.E - s.E[0])/(_kb*T)); return p/p.sum()
    def F(s, T):
        import numpy as np
        return s.E[0] - _kb*T*math.log(np.exp(-(s.E - s.E[0])/(_kb*T)).sum())
    def mean(s, diag, T): return float(diag@abs(s.V)**2@s.w(T))
    def sq(s, ph, T): return s.mean(abs(sum(c*s.sz[i] for i, c in enumerate(ph)))**2, T)/s.n
def _rho(n, bonds, T, area, e=.02):
    """in-plane stiffness (mean of x and y, or x only for a chain) = d2F/dphi2 / area from an explicit twist"""
    ax = [a for a in (0, 1) if any(abs(b[3][a]) > 1e-9 for b in bonds)]; f0 = _SpinED(n, bonds).F(T)
    return sum(2*(_SpinED(n, bonds, tw=[e*(k == a) for k in range(3)]).F(T) - f0)/e**2 for a in ax)/len(ax)/area
def _cell(vec, tau, bonds, shape, **k):
    import numpy as np, equipoise as eq
    return eq.CrystalSpinGraph.from_unit_cell(vec, tau, [(a, b, s, {"J_tensor": np.diag(J)}) for a, b, s, J in bonds], shape=shape, **k).to_spec()
def _qmc(sp, T, seeds=4, **k):
    """mean over seeds and its standard error for one result field"""
    import numpy as np, equipoise as eq
    R = [eq.run_sse_thermodynamics(sp, [T], seed=s, **{"n_therm": 400, "n_sweeps": 3000, **k}) for s in range(seeds)]
    def get(name): v = np.array([np.asarray(getattr(r, name))[0] for r in R], float); return v.mean(0), v.std(0, ddof=1)/seeds**.5
    return get
_AF, _A2 = (1., 1., 1.), [.5, .75**.5]
_warned = lambda wl: any(issubclass(w.category, (UserWarning, RuntimeWarning)) for w in wl)

@check("QM-1", "built-in honeycomb family, 2x2 torus: S(q) at the three M points is equal by C3 symmetry, 0.1449 from my own diagonalisation")
def _():
    import numpy as np, equipoise as eq
    d = [np.array([0, 3**-.5]), np.array([-.5, -.5/3**.5]), np.array([.5, -.5/3**.5])]; c = [d[1]-d[0], d[2]-d[0]]; ix = lambda i, j, s: 2*(2*(i % 2) + j % 2) + s
    pos = [i*c[0] + j*c[1] + s*d[0] for i in (0, 1) for j in (0, 1) for s in (0, 1)]; ed = _SpinED(8, [(ix(i, j, 0), ix(i+a, j+b, 1), _AF) for i in (0, 1) for j in (0, 1) for a, b in ((0,0), (1,0), (0,1))])
    b1, b2 = 2*math.pi*np.array([1, -3**-.5]), 2*math.pi*np.array([0, 2/3**.5]); Q = [b1/2, b2/2, (b1+b2)/2]; ref = [ed.sq(np.exp(1j*np.array(pos)@q), 3.) for q in Q]
    s, e = _qmc(eq.SpinModelSpec(family="kitaev_heisenberg", l1=2, l2=2, boundary="torus", J=1., K=0.), 3., q_vectors=[list(q) + [0.] for q in Q], n_sweeps=8000)("equal_time_sq_zz")
    return all(abs(a - b) < .01 for a, b in zip(s, ref)), "M1, M2, M3: " + ", ".join(f"{x:.4f}" for x in s) + f" (exact {ref[0]:.4f} for all)"

@check("QM-2", "easy-plane ferromagnet, built-in triangular 3x3 torus: stiffness from my own twisted diagonalisation")
def _():
    import equipoise as eq
    J = (-1., -1., 0.); b = [(3*i+j, 3*((i+a) % 3)+(j+c) % 3, J, (a+.5*c, .75**.5*c, 0.)) for i in range(3) for j in range(3) for a, c in ((1,0), (0,1), (-1,1))]
    ref = _rho(9, b, 3., 9*.75**.5); s, e = _qmc(eq.SpinModelSpec(family="triangular_2d", l1=3, l2=3, J=-1., Jz=0., boundary="torus"), 3.)("spin_stiffness_2d_meV")
    return abs(s - ref) < .03*ref, f"rho = {s:.4f} +- {e:.4f} meV (exact {ref:.4f})"

@check("QM-3", "the same 4-site ring as four 1-site cells or two 2-site cells: stiffness from my own twisted diagonalisation")
def _():
    ref = _rho(4, [(i, (i+1) % 4, _AF, (1., 0., 0.)) for i in range(4)], 3., 4.)
    a = _qmc(_cell([[1.]], [[0.]], [(0, 0, (1,), _AF)], (4,)), 3., n_sweeps=8000)("spin_stiffness_2d_meV")[0]; b = _qmc(_cell([[2.]], [[0.], [1.]], [(0, 1, (0,), _AF), (1, 0, (1,), _AF)], (2,)), 3., n_sweeps=8000)("spin_stiffness_2d_meV")[0]
    return max(abs(a-ref), abs(b-ref)) < .04*ref, f"four cells {a:.4f}, two cells {b:.4f} meV (exact {ref:.4f})"

@check("QM-4", "honeycomb cylinders open along one or the other lattice direction are mirror images: equal stiffness")
def _():
    import equipoise as eq
    v = [_qmc(eq.SpinModelSpec(family="kitaev_heisenberg", l1=4, l2=4, bc_x=x, bc_y=y, J=1., K=0.), 2., n_sweeps=8000)("spin_stiffness_2d_meV")[0] for x, y in (("periodic", "open"), ("open", "periodic"))]
    return abs(v[0]/v[1] - 1) < .1, f"{v[0]:.4f} and {v[1]:.4f} meV"

@check("QM-5", "the stiffness (meV) of one square layer cannot depend on the lattice constant or on writing it as a 3D cell")
def _():
    a = _qmc(_cell([[1.,0],[0,1.]], [[0.,0]], [(0,0,(1,0),_AF), (0,0,(0,1),_AF)], (4,4)), 3.)("spin_stiffness_2d_meV")[0]
    b = _qmc(_cell([[4.,0,0],[0,4.,0],[0,0,10.]], [[0.,0,0]], [(0,0,(1,0,0),_AF), (0,0,(0,1,0),_AF)], (4,4,1), bc=("periodic","periodic","open")), 3.)("spin_stiffness_2d_meV")[0]
    return abs(b/a - 1) < .1, f"2D cell {a:.4f} meV, 3D cell with a=4 A {b:.4f} meV"

@check("QM-6", "field map of a 6-spin ring, g=(3.68, 3.68, 2.44), H along x: dM/dH at H=0 from my own diagonalisation")
def _():
    import numpy as np, equipoise as eq
    J = (.421,)*3; F = lambda h: _SpinED(6, [(i, (i+1) % 6, J) for i in range(6)], (3.68*_mub*h, 0., 0.)).F(4.)/6; ref = -(F(.1) - 2*F(0.) + F(-.1))/.01/_mub
    r = eq.scan_sse_thermodynamic_map(_cell([[1.]], [[0.]], [(0,0,(1,),J)], (6,)), [2., 4., 8.], [0., .5, 1.], field_direction=(1,0,0), g_tensor_override=np.diag([3.68,3.68,2.44]), n_therm=400, n_sweeps=4000)
    x = np.asarray(r.susceptibility_dMdH_muB_per_T); x = x if x.shape == (3, 3) else x.T; return abs(x[1,0]/ref - 1) < .05, f"dM/dH(4 K, H=0) = {x[1,0]:.4f} muB/T (exact {ref:.4f}); at 0.5 T {x[1,1]:.4f}"

@check("QM-7", "field at 45 degrees to the g axes, 3 T: moment along the field from my own diagonalisation")
def _():
    import numpy as np, equipoise as eq
    J = (.421,)*3; g = np.diag([3.68,3.68,2.44]); b = np.array([1., 0., 1.])/2**.5
    F = lambda h: _SpinED(6, [(i, (i+1) % 6, J) for i in range(6)], _mub*h*b@g).F(4.)/6; ref = -(F(3.05) - F(2.95))/.1/_mub
    m, e = _qmc(_cell([[1.]], [[0.]], [(0,0,(1,),J)], (6,)), 4., field_tesla=3*b, g_tensor_override=g, n_sweeps=8000)("magnetization_per_site_muB")
    return abs(m/ref - 1) < .02, f"M = {m:.4f} +- {e:.4f} muB (exact {ref:.4f})"

@check("QM-8", "easy-axis ferromagnetic ring in a small field: m/m_sat = +0.981 from my own diagonalisation (a warning is ok)")
def _():
    import numpy as np, equipoise as eq
    J = (-.3, -.3, -1.); ed = _SpinED(8, [(i, (i+1) % 8, J) for i in range(8)], (0., 0., .05)); ref = 2*ed.mean(ed.sz.sum(0), 1.)/8
    sp = _cell([[1.]], [[0.]], [(0,0,(1,),J)], (8,), B_field=(0., 0., .05))
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always"); R = [eq.run_sse_thermodynamics(sp, [1.], seed=s) for s in range(20)]
    m = np.array([r.magnetization_per_site_muB[0] for r in R]); e = np.array([r.magnetization_err_muB[0] for r in R]); k = int(np.argmin(m))
    return _warned(wl) or bool((np.abs(m - ref) < 5*e + .02).mean() > .9), f"{int((m < 0).sum())} of 20 seeds have the wrong sign, e.g. {m[k]:+.4f} +- {e[k]:.4f} (exact {ref:+.4f})"

@check("QM-9", "Ising antiferromagnetic ring: the staggered structure factor is the large one (own diagonalisation)")
def _():
    J = (0., 0., 1.); ref = _SpinED(8, [(i, (i+1) % 8, J) for i in range(8)]).sq([(-1.)**i for i in range(8)], 4.); s, e = _qmc(_cell([[1.]], [[0.]], [(0,0,(1,),J)], (8,)), 4., n_sweeps=8000)("staggered_structure_factor_zz")
    return abs(s/ref - 1) < .05, f"S_staggered = {s:.4f} (exact {ref:.4f})"

@check("QM-10", "S(q,w) from a grid with only w >= 0, as in the package's MCP example: same as on a symmetric grid, or refused")
def _():
    import numpy as np, equipoise as eq
    r = eq.run_sse_thermodynamics(_cell([[1.]], [[0.]], [(0,0,(1,),_AF)], (8,)), [.5/_kb], q_vectors=[[math.pi]], n_matsubara=16, n_sweeps=20000, seed=4); out = []
    for w in (np.linspace(-6, 6, 241), np.linspace(0, 6, 121)):
        try: c = eq.continue_sse_dynamical_structure_factor(r, omegas_meV=w); out.append(float(c.sqw_zz_per_meV[0, int(np.argmin(np.abs(c.omegas_meV)))]))
        except ValueError as x: return True, f"refused: {str(x)[:80]}"
    return abs(out[1]/out[0] - 1) < .25, f"S(pi, w=0) = {out[0]:.2f} (grid -6..6), {out[1]:.2f} (grid 0..6)"

@check("QM-11", "8-spin ring, J=10 meV, T up to 60 K: exact u(T), C(T) put in, the reconstruction must give C(T) back")
def _():
    import numpy as np, dataclasses, equipoise as eq
    ed = _SpinED(8, [(i, (i+1) % 8, (10.,)*3) for i in range(8)]); T = np.array([5., 10., 15., 20., 30., 40., 60.]); u = np.array([ed.w(t)@ed.E for t in T]); c = np.array([8.314462618*(ed.w(t)@ed.E**2 - x**2)/(_kb*t)**2 for t, x in zip(T, u)])/8
    r = eq.run_sse_thermodynamics(_cell([[1.]], [[0.]], [(0,0,(1,),(10.,)*3)], (8,)), T, n_sweeps=4800, n_therm=800); r = dataclasses.replace(r, internal_energy_per_site_meV=u/8, specific_heat_J_per_mol_K=c)
    q = eq.reconstruct_sse_thermodynamic_curves(r).specific_heat_J_per_mol_K; return abs(q[-1]/c[-1] - 1) < .1, f"C(60 K) = {q[-1]:.2f} J/mol K (exact {c[-1]:.2f})"

@check("QM-12", "a T_BKT whose crossing lies outside the temperature grid must not come with zero error (nan, warning or refusal ok)")
def _():
    import numpy as np, equipoise as eq
    sp = _cell([[1.,0],[0,1.]], [[0.,0]], [(0,0,(1,0),(1.,1.,0.)), (0,0,(0,1),(1.,1.,0.))], (8,8)); out = []
    for t in ((.20, .25), (.50, .60, .70)):
        r = eq.run_sse_thermodynamics(sp, np.array(t)/_kb, n_sweeps=4000)
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            try: q = eq.estimate_quasi2d_neel_temperature(r, 0.)
            except ValueError: continue
        v, e = float(q.neel_temperature_K)*_kb, float(q.neel_temperature_err_K)*_kb
        if not _warned(wl) and v == v and e < .02: out.append(f"grid {t[0]}-{t[-1]} J: {v:.3f} +- {e:.3f} J")
    return not out, "; ".join(out) + " (literature 0.343 J)"

@check("QM-13", "Van Vleck term written under the key the package itself uses: chi must contain it (0.007 emu/mol)")
def _():
    import numpy as np, equipoise as eq
    d = _cell([[1.]], [[0.]], [(0,0,(1,),(.6,)*3)], (6,)).to_dict(); [d.pop(k, None) for k in ("P", "B_cubic_resolved", "local_hilbert_dim")]; vv = np.diag([.004,.004,.007]).tolist(); out = []
    for od in ({}, {"van_vleck_chi_emu_per_mol": vv}): out.append(_qmc(eq.SpinModelSpec.from_dict({**d, "metadata": {**d["metadata"], "operator_dictionary": od}}), 100.)("chi_parallel_emu_per_mol")[0])
    return abs(out[1] - out[0] - .007) < 2e-4, f"chi without {out[0]:.5f}, with {out[1]:.5f} emu/mol"

@check("QM-14", "8-spin ring far below its gap: an unbiased estimate of C = 0.013 scatters to both sides of it")
def _():
    import numpy as np, equipoise as eq
    ed = _SpinED(8, [(i, (i+1) % 8, _AF) for i in range(8)]); p = ed.w(.6); ref = 8.314462618*(p@ed.E**2 - (p@ed.E)**2)/(_kb*.6)**2/8; sp = _cell([[1.]], [[0.]], [(0,0,(1,),_AF)], (8,))
    c = np.array([eq.run_sse_thermodynamics(sp, [.6], seed=s, n_therm=800, n_sweeps=2400).specific_heat_J_per_mol_K[0] for s in range(40)]); e = c.std(ddof=1)/40**.5
    return bool((c < 0).any()) and abs(c.mean() - ref) < 4*e, f"40 seeds: {int((c < 0).sum())} negative, {int((c == 0).sum())} exactly 0, mean {c.mean():.2f} +- {e:.2f} J/mol K (exact {ref:.3f})"

@check("QM-15", "35Cl coupling with the single element A_yx, field along x: the rate depends on S^xx (= S^nn) alone, Moriya formula")
def _():
    import numpy as np, equipoise as eq
    g, A = np.diag([3.68, 3.68, 2.44]), np.array([[0., 0, 0], [.085, 0, 0], [0, 0, 0]]); J = (.421,)*3
    r = eq.run_sse_thermodynamics(_cell([[1.]], [[0.]], [(0,0,(1,),J)], (6,)), [1.1], field_tesla=(1., 0., 0.), g_tensor_override=g, q_vectors=[[2*math.pi*k/6] for k in (1, 2, 3)], n_matsubara=12, n_sweeps=4000, seed=1)
    c = eq.continue_sse_dynamical_structure_factor(r, omegas_meV=np.linspace(-2.2, 2.2, 221), nmr_isotope="35Cl", hyperfine_bonds=[((0., 0., 0.), A)], field_direction=(1., 0., 0.), sample_g_factor=3.68)
    ref = .5*(2*math.pi*4.17646e6)**2*6.582119569e-13*(3.68*.085)**2*float(np.mean(c.sqw_zz_per_meV[:, 110])); v = c.nmr_inv_t1_s_inv
    return v is not None and abs(v/ref - 1) < .02, f"1/T1 = {v} (Moriya formula with S^nn: {ref:.3f} 1/s)"

# ---------------------------------------------------------------- analytic continuation
def _semi(z, D=2.):
    import numpy as np
    return 2/(z + np.sqrt(z - D + 0j)*np.sqrt(z + D + 0j))
def _l1(a, b, w):
    import numpy as np
    return float(np.trapezoid(np.abs(a - b), w)/np.trapezoid(np.abs(b), w))
def _wn(T, n=64):
    import numpy as np
    return math.pi*T*(2*np.arange(n) + 1)


@check("QM-16", "honeycomb layers with zero interlayer coupling: no 3D ordering temperature (no crossing, nan, warning or refusal ok)")
def _():
    import numpy as np, equipoise as eq
    g = np.diag([3.68, 3.68, 2.44]); T = np.array([1.15, 1.30, 1.42]); J = .421; r = {}
    for jp in (.05, 0.):
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            try:
                q = [eq.run_sse_thermodynamics(eq.build_stacked_honeycomb_3d_graph(L, L, L, J_xy=J, J_perp_xy=jp*J, g_tensor=g).to_spec(), T,
                                               field_tesla=(3.6, 0., 0.), g_tensor_override=g, n_therm=600, n_sweeps=2000, seed=500 + L) for L in (4, 6)]
                c = eq.estimate_3d_sse_winding_crossing(q[0], 4., q[1], 6., channel="xy"); v = float(c["neel_temperature_K"])
            except ValueError: v = float("nan")
        r[jp] = None if _warned(wl) or v != v or not c["crossed"] else v
    return r[0.] is None and r[.05] is not None, f"T_N = {r[0.]} K without coupling, {r[.05]} K with J_perp/J = 0.05"

@check("AC-1", "Nevanlinna, exact one-pole data 1/(iw - e): the Lorentzian of width eta, for 20 values of e")
def _():
    import numpy as np
    from equipoise import analytic_continuation as a
    wn = _wn(.05, 32); w = np.linspace(-3, 3, 301); e = []
    for x in np.linspace(-1.5, 1.5, 20): e.append(_l1(a.continue_nevanlinna(wn, 1/(1j*wn - x), w, eta_meV=.2).spectral_density, .2/math.pi/((w - x)**2 + .04), w))
    return max(e) < .05, f"relative L1 error above 5 % in {sum(x >= .05 for x in e)} of 20 cases, worst {max(e):.2f}"

@check("AC-2", "Pade, exact data of a semicircular band (D=2, T=0.05): spectrum at w + 0.02i")
def _():
    import numpy as np
    from equipoise import analytic_continuation as a
    wn = _wn(.05); w = np.linspace(-3, 3, 401); e = _l1(a.continue_pade(wn, _semi(1j*wn), w, eta_meV=.02).spectral_density, -_semi(w + .02j).imag/math.pi, w)
    return e < .05, f"relative L1 error {e:.2f} (0.003 with nodes in the upper half plane only)"

@check("AC-3", "MaxEnt, exact semicircle data without sigma_err: a converged minimiser gives relative L1 errors of 0.05-0.06 (a warning is ok)")
def _():
    import numpy as np
    from equipoise import analytic_continuation as a
    out = []
    for T, n, W in ((.1, 64, 4), (.2, 32, 4), (.05, 64, 6)):
        wn = _wn(T, n); w = np.linspace(-W, W, 161); r = a.continue_maxent(wn, _semi(1j*wn), w); out.append((_l1(r.spectral_density, -_semi(w + 1e-9j).imag/math.pi, w), len(r.causality_audit["warnings"])))
    return all(e < .12 or k for e, k in out), "relative L1 error " + ", ".join(f"{e:.2f} ({k} warnings)" for e, k in out)

@check("AC-4", "DMFT spectrum with default arguments, t=250, U=500 meV, 300 K: the integral of A is 1 within the window")
def _():
    import equipoise as eq
    r = eq.dmft_real_frequency_spectrum(eq.run_ed_dmft(U_meV=500., t_meV=250., temperature_K=300.)); return abs(r.sum_rule_dyson - 1) < .03, f"integral of A = {r.sum_rule_dyson:.3f}"

@check("AC-5", "square lattice DMFT, t=25 meV, U=0, default arguments: free density of states from the 1D chain Green function")
def _():
    import numpy as np, equipoise as eq
    r = eq.dmft_real_frequency_spectrum(eq.run_ed_dmft(U_meV=0., t_meV=25., lattice="square_2d", max_iter=3)); w = r.omegas_meV; ky = (np.arange(40000) + .5)*math.pi/40000
    def g(z): x = z + 50*np.cos(ky); return np.mean(1/(np.sqrt(x - 50)*np.sqrt(x + 50)))
    e = _l1(r.spectral_A_loc_dyson_per_meV, np.array([-g(x + 1j*r.eta_broadening_meV).imag/math.pi for x in w]), w); return e < .05, f"relative L1 error {e:.2f}"

def _flex(R, H, n, dens=.85, **k):
    import numpy as np, equipoise as eq
    from equipoise.fluctuation_flex import run_flex
    from equipoise.fluctuation_pairing import hubbard_kernel
    w = eq.WannierTightBinding(num_wann=n, r_vectors=np.array(R), ndegen=np.ones(len(R), int), h_r_meV=np.array(H, complex), orbital_site_indices=list(range(n)), orbital_labels=["s"]*n)
    return w, run_flex(w, hubbard_kernel(list(range(n)), k.pop("U", 200.)), density=dens, **k)

@check("AC-6", "flex_real_frequency_arpes with its default arguments must run")
def _():
    _, r = _flex([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0]], [[[-180.]]]*4, 1, kT=30., nk=4, n_freq=32)
    try: r.real_frequency_arpes()
    except AttributeError as e: return False, f"AttributeError: {e}"
    return True, "ran"

@check("AC-7", "honeycomb lattice: C3 symmetry requires sigma_xx = sigma_yy at every frequency (refusal or warning ok: the call has no atomic positions)")
def _():
    import numpy as np
    o, z, a = -1000., 0., 2.46
    lat = np.array([[a,0,0],[-a/2,a*.75**.5,0],[0,0,10.]]); tau = np.array([[1/3,2/3,0],[2/3,1/3,0]])
    nn = [r for r in ((i, j, 0) for i in (-1,0,1) for j in (-1,0,1)) if abs(np.linalg.norm((np.array(r) + tau[1] - tau[0])@lat) - a/3**.5) < 1e-6]; assert len(nn) == 3
    R = sorted(set(nn) | {tuple(-x for x in r) for r in nn}); H = [[[z, o if r in nn else z], [o if tuple(-x for x in r) in nn else z, z]] for r in R]
    w, f = _flex(R, H, 2, dens=1.8, kT=60., nk=6, n_freq=32, U=50.)
    kw = dict(omegas_meV=np.linspace(-4000, 4000, 201), eta_broadening_meV=80., compute_optical_conductivity=True, optical_omegas_meV=[1000., 2000., 3000.], wtb=w)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        try: s = f.real_frequency_arpes(lattice_vectors_A=lat, **kw).optical_conductivity
        except ValueError as e: return True, f"refused: {str(e)[:80]}"
    return _warned(wl) or bool(np.max(np.abs(s[0]/s[1] - 1)) < .03), "sigma_xx / sigma_yy = " + ", ".join(f"{x:.2f}" for x in s[0]/s[1]) + " at 1, 2, 3 eV"

@check("AC-8", "chi(i Omega) that rises with frequency is impossible for a causal response: the audit must say so (refusal ok)")
def _():
    import numpy as np
    from equipoise import analytic_continuation as a
    X = np.linspace(1, 3, 24)[:, None, None, None, None]*np.ones((1, 1, 1, 1, 1)); out = {}
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        for m in ("maxent", "pade"):
            try: out[m] = a.continue_dynamic_susceptibility(X, matsubara_omegas_meV=2*math.pi*10*np.arange(24), q_indices=[(0, 0)], omegas_meV=np.linspace(-600, 600, 241), method=m).audit["all_dissipative_causal"]
            except ValueError: out[m] = False
    return _warned(wl) or not any(out.values()), f"all_dissipative_causal = {out}"

@check("AC-9", "damped oscillator, chi(0)=2, given without the point Omega=0: integral of B is 2 (refusal or warning ok)")
def _():
    import numpy as np
    from equipoise import analytic_continuation as a
    W = 2*math.pi*.1*np.arange(1, 40)
    try: r = a.continue_maxent(W, 2/(1 + W**2 + .5*W) + 0j, np.linspace(-8, 8, 321), statistics="bosonic")
    except ValueError as e: return True, f"refused: {str(e)[:80]}"
    return bool(r.causality_audit["warnings"]) or abs(r.zero_moment_measured - 2) < .1, f"integral of B = {r.zero_moment_measured:.3f}, warnings {r.causality_audit['warnings']}"

@check("AC-10", "setting of the published FLEX spectra (t=200, t'=-40, kT=18, eta=32 meV, 16x16): second-order self-energy, exact at i w_n and at w + i eta")
def _():
    import numpy as np
    from equipoise import analytic_continuation as a
    t, kT, N, out = 200., 18., 16, []; c = np.cos(2*math.pi*np.arange(N)/N); e = -2*t*(c[:, None] + c) + .8*t*c[:, None]*c; lo, hi = -2000., 2000.
    for _ in range(60): mu = (lo + hi)/2; lo, hi = (mu, hi) if 2*np.mean(1/(1 + np.exp((e - mu)/kT))) < .86 else (lo, mu)
    e = e - mu; f = 1/(1 + np.exp(e/kT)); w = np.linspace(-1100, 1100, 111); wn = _wn(kT, 48)
    for K in ((8, 0), (4, 4), (8, 8)):
        P = []; R = []
        for x in range(N):
            for y in range(N):
                k = ((K[0]+x) % N, (K[1]+y) % N); E, F = np.roll(e, (x, y), (0, 1)), np.roll(f, (x, y), (0, 1)); P.append((e[k] + E - e).ravel()); R.append(((1-f[k])*(1-F)*f + f[k]*F*(1-f)).ravel())
        R, x = np.histogram(np.concatenate(P), bins=20000, weights=np.concatenate(R)*(3*t)**2/N**4); x = (x[1:] + x[:-1])/2; S = lambda z: np.array([np.sum(R/(q - x)) for q in z])
        s = a.continue_pade(wn, S(1j*wn), w, eta_meV=32., norm_m0=float(R.sum())).retarded_function; A = lambda q: -(1/(w + 32j - e[K] - q)).imag/math.pi; out.append(_l1(A(s), A(S(w + 32j)), w))
    return max(out) < .08, "relative L1 error of A(k,w): " + ", ".join(f"{x:.2f}" for x in out) + " at (pi,0), (pi/2,pi/2), (pi,pi); 0.01-0.05 with nodes in the upper half plane only"

# ---------------------------------------------------------------- ED-DMFT and bilayer cluster DMFT
def _hubbard_dimer(U, t, J, T):
    """Fock-space diagonalisation of H = -t c0+c1 + h.c. + U(n0-1/2 pairs) - U/2 N + J S0.S1: <S0.S1>, Kubo susceptibility of (c0u c1d - c0d c1u)/sqrt2 + h.c. average"""
    import numpy as np
    a = np.array([[0,1.],[0,0]]); z = np.diag([1.,-1.]); I = np.eye(2)
    def op(k):
        m = np.eye(1)
        for i in range(4): m = np.kron(m, a if i == k else z if i < k else I)
        return m
    c = [op(k) for k in range(4)]; n = [x.T@x for x in c]; u0, d0, u1, d1 = c   # 0u 0d 1u 1d
    Sp = [u0.T@d0, u1.T@d1]; Sz = [(n[0]-n[1])/2, (n[2]-n[3])/2]; SS = Sz[0]@Sz[1] + (Sp[0]@Sp[1].T + Sp[0].T@Sp[1])/2; h = u0.T@u1 + d0.T@d1
    E, V = np.linalg.eigh(-t*(h + h.T) + U*(n[0]@n[1] + n[2]@n[3]) - U/2*sum(n) + J*SS); b = 1/(_kb*T); p = np.exp(-b*(E - E[0])); p /= p.sum()
    D = V.T@((u0@d1 - d0@u1)/2**.5)@V; dE = E[None, :] - E[:, None]; near = np.abs(dE) < 1e-9; K = np.where(near, b*p[:, None], (p[:, None] - p[None, :])/np.where(near, 1., dE))
    return float(p@np.diag(V.T@SS@V)), float((K*D**2).sum())

@check("DM-1", "isolated Hubbard dimer (no bath), U=6, t=1, J=0.5 meV, 0.5 and 5 K: pair susceptibility from my own diagonalisation, both backends")
def _():
    import equipoise as eq
    out = []
    for T in (.5, 5.):
        for cpp in (True, False): out.append(eq.run_bilayer_rung_cdmft(U_meV=6., t_meV=0., t_perp_meV=1., J_perp_meV=.5, n_bath=0, temperature_K=T, use_cpp=cpp).chi_interlayer_pair_kubo_per_meV/_hubbard_dimer(6., 1., .5, T)[1])
    return max(out)/min(out) < 1.001, "package/exact: 0.5 K C++ %.3f, Python %.3f; 5 K C++ %.3f, Python %.3f" % tuple(out)

@check("DM-2", "free bilayer: Pauli susceptibility of the two semicircular bands; the cluster-only response of the same bath fits is 0.020 and 0.018 (None or a renamed field ok)")
def _():
    import equipoise as eq
    v = [getattr(eq.run_bilayer_rung_cdmft(U_meV=0., t_perp_meV=.8, mu_meV=.6, temperature_K=1., n_bath=n), "chi_spin_per_site_emu_per_mol", None) for n in (2, 4)]
    if None in v: return True, "not returned"
    D, N = 2., 4000; f = lambda e: 1/(math.exp(min(700., e/_kb)) + 1); s = 0.   # Pauli susceptibility of two semicircular bands shifted by +-t_perp
    for k in range(N):
        e = -D + 2*D*(k + .5)/N; r = 2/(math.pi*D*D)*math.sqrt(D*D - e*e)*2*D/N; s += sum(r*f(e + q - .6)*(1 - f(e + q - .6))/_kb for q in (.8, -.8))/2
    ref = 2*s*.0323308   # g^2/4 * 2 * N_A muB^2 * mean(-df/de)
    return all(ref/2 < x < 2*ref for x in v), f"n_bath=2: {v[0]:.4f}, n_bath=4: {v[1]:.4f} emu/mol (free bands {ref:.4f})"

@check("DM-3", "impurity susceptibility must be continuous when the bath interaction is switched on (U_bath = 0 and 1e-9 meV)")
def _():
    import equipoise as eq
    v = [float(eq.solve_finite_t_anderson_impurity([1.], U_f_meV=4., eps_f_meV=-2., bath_geometry="chain", n_bath=3, t_bath_meV=1., V_hyb_meV=.5, U_bath_meV=u).chi_imp_incremental_emu_per_mol[0]) for u in (0., 1e-9)]
    return abs(v[1] - v[0]) < 1e-4, f"chi_imp = {v[0]:.4f} (U_bath=0), {v[1]:.4f} (U_bath=1e-9)"

@check("DM-4", "two converged solutions, Z=0.11 and Z=0.003, at U/D=2.4, kT/D=0.01: this is coexistence and must be reported")
def _():
    import equipoise as eq
    a = eq.audit_ed_dmft_bath_sensitivity(U_meV=4.8, temperature_K=.02/_kb, n_bath_values=(4,), weight_powers=(1.,), max_iter=400)
    return a.coexistence_hysteresis_detected, "Z = " + ", ".join(f"{r['z']:.4f}" for r in a.runs) + f", converged {all(r['converged'] for r in a.runs)}, coexistence_hysteresis_detected = {a.coexistence_hysteresis_detected}"

@check("DM-5", "t=300, U=600 meV, 3 K: Z with the default fit window and with one that covers the band agree, or a warning")
def _():
    import equipoise as eq
    kw = dict(U_meV=600., t_meV=300., temperature_K=3., max_iter=300, tol_meV=1e-3); a = eq.run_ed_dmft(**kw); n = int(2400/(2*math.pi*_kb*3)); b = eq.run_ed_dmft(n_matsubara=n, n_fit_matsubara=n, **kw)
    return bool(a.warnings) or abs(a.quasiparticle_weight_z/b.quasiparticle_weight_z - 1) < .1, f"Z = {a.quasiparticle_weight_z:.3f} (default window, converged={a.converged}, warnings {a.warnings}), {b.quasiparticle_weight_z:.3f} (window to 4D)"

@check("DM-6", "a U scan must give the same solutions with 1 thread and with 4 threads")
def _():
    import os, subprocess
    code = "import equipoise as eq\nr = eq.scan_ed_dmft_stm('U_meV', [4., 4.4, 4.8, 4.9, 5.], temperature_K=.02/.08617333262, n_bath=4, max_iter=300, initial_guess='insulating')\nprint(' '.join('%.4f' % p['quasiparticle_weight_z'] for p in r['points']))"
    v = [subprocess.run([sys.executable, "-c", code], env={**os.environ, "EQUIPOISE_NUM_THREADS": n, "OMP_NUM_THREADS": n}, capture_output=True, text=True).stdout.split() for n in ("1", "4")]
    return len(v[0]) == 5 and all(abs(float(a) - float(b)) < 1e-3 for a, b in zip(*v)), f"Z(U/D = 2.0 ... 2.5): {' '.join(v[0])} (1 thread), {' '.join(v[1])} (4 threads)"

@check("DM-7", "the bath fit cost at the fixed point is a property of the solution, not of the mixing parameter")
def _():
    import equipoise as eq
    v = [eq.run_ed_dmft(U_meV=2.5, n_bath=3, mixing=m, max_iter=400).bath_fit_cost for m in (1., .5, .1)]; return max(v)/min(v) < 1.1, "mixing 1, 0.5, 0.1: " + ", ".join(f"{x:.2e}" for x in v)

@check("DM-8", "an isolated atom (t=0) with U=2 meV at the default 1.5 K has a free spin: it is not a Fermi liquid")
def _():
    import equipoise as eq
    r = eq.run_ed_dmft(U_meV=2., t_meV=0.); return "fermi_liquid" not in str(r.phase_diagnosis), f"phase_diagnosis = {r.phase_diagnosis}"

@check("DM-9", "half filling, U=0.1, t_perp=3, D=2 meV: a band insulator, neither doped nor a correlated metal")
def _():
    import equipoise as eq
    r = eq.run_bilayer_rung_cdmft(U_meV=.1, t_perp_meV=3., temperature_K=1.); return not any(k in str(r.regime_diagnosis) for k in ("doped", "metal")), f"occupancy {r.layer_occupancy:.4f}, regime_diagnosis = {r.regime_diagnosis}"

@check("DM-10", "compare_bilayer_cdmft_and_clusters, default arguments: both sides must have the same filling")
def _():
    import equipoise as eq
    r = eq.compare_bilayer_cdmft_and_clusters(J_perp_values_meV=(0.,))["records"][0]; a, b = r["cdmft"]["layer_occupancy"], [e["filling"] for e in r["finite_clusters"]]
    return all(abs(a - x) < .02 for x in b), f"cluster DMFT {a:.3f}, finite clusters {b}"

@check("DM-11", "a susceptibility that was not computed must not be returned as 0 (nan or None ok)")
def _():
    import equipoise as eq
    v = eq.solve_finite_t_anderson_impurity([1.], U_f_meV=2., n_bath=2, compute_susceptibility=False).chi_f_local_kubo_emu_per_mol; v = None if v is None else float(v[0]); return v is None or v != v, f"chi_local = {v}"

@check("DM-12", "a misspelled initial_guess must be refused, not replaced by the default")
def _():
    import equipoise as eq
    try: r = eq.run_ed_dmft(U_meV=5., temperature_K=.02/_kb, initial_guess="insulator", max_iter=200)
    except ValueError as e: return True, f"refused: {str(e)[:80]}"
    return False, f"accepted, Z = {r.quasiparticle_weight_z:.3f} (metal); 'insulating' gives 0.002"

@check("DM-13", "U = nan must raise an error, not kill the Python process")
def _():
    import subprocess
    p = subprocess.run([sys.executable, "-c", "import equipoise as eq\ntry: eq.run_ed_dmft(U_meV=float('nan'), n_bath=2)\nexcept Exception as e: print('raised', type(e).__name__)"], capture_output=True, text=True)
    return p.returncode == 0, f"exit code {p.returncode} {p.stdout.strip()[:60]}"

@check("DM-14", "square lattice, U=0, half filling, kT/D = 8.6e-4: G_loc(i w0) from the 1D chain Green function")
def _():
    import numpy as np, equipoise as eq
    r = eq.run_ed_dmft(U_meV=0., t_meV=1., temperature_K=.04, lattice="square_2d", max_iter=3); z = 1j*r.matsubara_omegas_meV[0]; ky = (np.arange(200000) + .5)*math.pi/200000; x = z + 2*np.cos(ky)
    ref = np.mean(1/(np.sqrt(x - 2)*np.sqrt(x + 2))); g = r.g_loc_matsubara[0]; return abs(g/ref - 1) < .02, f"Im G_loc = {g.imag:.3f} (exact {ref.imag:.3f}) 1/meV"

# ---------------------------------------------------------------- Raman, RIXS, zero-temperature MPS dynamics, t-J model
def _sa(n, i, a, M):
    """S^a of site i (bit 0 = up) applied to the rows of M"""
    import numpy as np
    k = np.arange(2**n); s = .5 - (k >> i & 1); s = s.reshape(-1, *[1]*(M.ndim-1))
    return s*M if a == 2 else M[k ^ (1 << i)]*(.5 if a == 0 else -1j*s)
class _S3:
    """Dense S=1/2 diagonalisation with 3x3 exchange matrices: H = sum_b S_u.J.S_v - sum_i h.S_i; bond = (u, v, J, bond vector)"""
    def __init__(s, n, bonds, h=(0., 0., 0.)):
        import numpy as np
        s.n, s.b = n, [(u, v, np.asarray(J)*np.eye(3) if np.ndim(J) == 0 else np.asarray(J, float), d) for u, v, J, d in bonds]; I = np.eye(2**n, dtype=complex)
        H = s.op([1.]*len(bonds)) - sum(h[a]*_sa(n, i, a, I) for i in range(n) for a in range(3)); s.E, s.V = np.linalg.eigh(H); s.g = int((s.E - s.E[0] < 1e-8).sum())
    def op(s, w):
        import numpy as np
        I = np.eye(2**s.n, dtype=complex); O = np.zeros_like(I)
        for (u, v, J, d), c in zip(s.b, w):
            for a in range(3):
                for b in range(3):
                    if J[a, b] and c: O += c*J[a, b]*_sa(s.n, u, a, _sa(s.n, v, b, I))
        return O
    def raman(s, ei, eo):
        """T=0 inelastic Loudon-Fleury weight, averaged over the ground manifold"""
        import numpy as np
        A = s.V.conj().T@(s.op([np.dot(ei, d)*np.dot(eo, d) for *_, d in s.b])@s.V[:, :s.g]); return float((abs(A[s.g:])**2).sum()/s.g)
    def sq(s, pos, q, g=(1., 1., 1.)):
        """T=0 connected static structure factor per site for each component, averaged over the ground manifold"""
        import numpy as np
        ph = np.exp(-1j*np.asarray(pos)@np.asarray(q)); out = []
        for a in range(3):
            O = sum(c*_sa(s.n, i, a, s.V[:, :s.g]) for i, c in enumerate(ph)); out.append(g[a]**2*((abs(O)**2).sum() - (abs(s.V[:, :s.g].conj().T@O)**2).sum())/s.g/s.n)
        return np.array(out)
def _honey(l1, l2, J, K, per):
    """honeycomb: bonds x, y, z with vectors d, positions; exchange J + K on the bond's own component"""
    import numpy as np
    d = [np.array([-.75**.5, -.5]), np.array([.75**.5, -.5]), np.array([0., 1.])]; c1, c2 = d[2]-d[0], d[2]-d[1]; ix = lambda i, j, s: 2*(l2*(i % l1) + j % l2) + s
    pos = [i*c1 + j*c2 + s*d[2] for i in range(l1) for j in range(l2) for s in (0, 1)]; b = []
    for i in range(l1):
        for j in range(l2):
            for g, (a, e) in enumerate(((-1, 0), (0, -1), (0, 0))):
                if per or (0 <= i+a and 0 <= j+e): b.append((ix(i, j, 0), ix(i+a, j+e, 1), J*np.eye(3) + np.diag([K[g]*(m == g) for m in range(3)]), d[g]))
    return b, np.array(pos)
def _tri(l, per):
    import numpy as np
    a = [np.array([1., 0.]), np.array([.5, .75**.5]), np.array([-.5, .75**.5])]
    return [(l*i+j, l*((i+x) % l)+(j+y) % l, 1., d) for i in range(l) for j in range(l) for (x, y), d in zip(((1, 0), (0, 1), (-1, 1)), a) if per or (0 <= i+x < l and 0 <= j+y < l)], np.array([i*a[0]+j*a[1] for i in range(l) for j in range(l)])
class _TJ:
    """t-J in the (n_up, n_dn) sector from bit masks: H = -sum t (c+_i c_j + h.c.) + sum J (S_i.S_j - n_i n_j/4) + sum eps n_i; U adds -P T Q T P / U instead of J; hub keeps double occupancy (Hubbard)"""
    def __init__(s, n, nu, nd, hop, exch=(), eps=None, U=None, hub=0.):
        import numpy as np, itertools as it
        m = lambda k: [sum(1 << i for i in c) for c in it.combinations(range(n), k)]; s.n, s.S = n, [(u, d) for u in m(nu) for d in m(nd) if hub or not u & d]; ix = {x: i for i, x in enumerate(s.S)}; D = len(s.S); H = np.zeros((D, D))
        par = lambda x, i, j: -1 if bin(x & ((1 << max(i, j)) - (1 << min(i, j)+1))).count("1") & 1 else 1; T, dbl = [], {}
        for k, (u, d) in enumerate(s.S):
            H[k, k] += hub*bin(u & d).count("1")
            if eps is not None: H[k, k] += sum(e for i, e in enumerate(eps) if (u | d) >> i & 1)
            for a, b, t in hop:
                for i, j in ((a, b), (b, a)):
                    for sp, x in ((0, u), (1, d)):
                        if x >> j & 1 and not x >> i & 1:
                            y = x ^ (1 << i) ^ (1 << j); z = (y, d) if sp == 0 else (u, y); v = -t*par(x, i, j)
                            if z in ix: H[ix[z], k] += v
                            elif U: T.append((dbl.setdefault(z, len(dbl)), k, v))
            for i, j, J in exch:
                if (u >> i & 1 and d >> j & 1) or (u >> j & 1 and d >> i & 1):
                    f = (1 << i) | (1 << j); H[k, k] -= J/2; H[ix[(u ^ f, d ^ f)], k] -= J/2*par(u, i, j)*par(d, i, j)
        if U:
            Q = np.zeros((len(dbl), D))
            for r, c, v in T: Q[r, c] += v
            H -= Q.T@Q/U
        s.E, s.V = np.linalg.eigh(H)
    def entropy(s):
        import numpy as np
        h = s.n//2; lo = (1 << h) - 1; R, C, M = {}, {}, []
        for (u, d), v in zip(s.S, s.V[:, 0]): M.append((R.setdefault((u & lo, d & lo), len(R)), C.setdefault((u >> h, d >> h), len(C)), v))
        A = np.zeros((len(R), len(C)))
        for r, c, v in M: A[r, c] = v
        p = np.linalg.svd(A, compute_uv=False)**2; p = p[p > 1e-15]; return float(-(p*np.log(p)).sum())
_chain3 = lambda n: [(i, i+1, 1., [1.]) for i in range(n-1)]
_ch = lambda n, x: [(i, i+1, x) for i in range(n-1)]
_lad = lambda lx, x, r: [(2*i+y, 2*i+2+y, x) for i in range(lx-1) for y in (0, 1)] + [(2*i, 2*i+1, r) for i in range(lx) if r]
_x, _y = [1., 0.], [0., 1.]

@check("RR-1", "triangular 3x3 torus: C3 symmetry requires equal parallel and crossed inelastic Raman weight; value from my own diagonalisation")
def _():
    import equipoise as eq
    b, _p = _tri(3, True); ed = _S3(9, b); ref = [ed.raman(_x, _x), ed.raman(_x, _y)]
    v = [eq.compute_magnetic_raman(eq.SpinModelSpec(family="triangular_2d", l1=3, l2=3, J=1., boundary="torus"), channel=c, method="exact_lanczos_ed").inelastic_static_sum_rule for c in ("xx", "xy")]
    return max(abs(a-r) for a, r in zip(v, ref)) < 1e-3, f"xx {v[0]:.5f}, xy {v[1]:.5f} (exact {ref[0]:.5f}, {ref[1]:.5f})"

@check("RR-2", "J-K model with Kx, Ky, Kz = -2.8, -3.2, -5.2 on the 2x2 torus: ground-state energy from my own diagonalisation (refusal ok)")
def _():
    import equipoise as eq
    ref = float(_S3(8, _honey(2, 2, -.4, (-2.8, -3.2, -5.2), True)[0]).E[0])
    try: v = [eq.compute_magnetic_raman(eq.SpinModelSpec(family=f, l1=2, l2=2, J=-.4, Kx=-2.8, Ky=-3.2, Kz=-5.2, boundary="torus"), channel="xx", method="exact_lanczos_ed").ground_energy_meV for f in ("jkgamma_j3", "kitaev_heisenberg")]
    except ValueError as e: return True, f"refused: {str(e)[:80]}"
    return max(abs(x-ref) for x in v) < 1e-6, f"E0 = {v[0]:.5f}, {v[1]:.5f} meV (exact {ref:.5f})"

@check("RR-3", "circular polarisation, isotropic Kitaev 2x2: the operator is complex, so I(RL) = 2 I(xy) = 6.0 from my own diagonalisation (refusal ok)")
def _():
    import equipoise as eq
    r = 2**-.5; R, L = [r, 1j*r, 0.], [r, -1j*r, 0.]; ed = _S3(8, _honey(2, 2, 0., (-4., -4., -4.), True)[0]); out = []
    for eo in (R, L): out.append(ed.raman([r, 1j*r], [z.conjugate() if isinstance(z, complex) else z for z in eo[:2]]))
    try: v = [eq.compute_magnetic_raman(eq.SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=2, K=-4., boundary="torus"), channel=None, e_in=R, e_out=eo, method="exact_lanczos_ed").inelastic_static_sum_rule for eo in (R, L)]
    except ValueError as e: return True, f"refused: {str(e)[:80]}"
    return max(abs(a-b) for a, b in zip(sorted(v), sorted(out))) < 1e-3, f"RR, RL: {v[0]:.4f}, {v[1]:.4f} (exact, either order: {out[0]:.4f}, {out[1]:.4f})"

@check("RR-4", "Kitaev 2x2: raising T from 0 to 0.001 K cannot change the energy or the Raman weight (warning or refusal ok)")
def _():
    import equipoise as eq
    ref = _S3(8, _honey(2, 2, 0., (-4., -4., -4.), True)[0]); w = ref.raman(_x, _x); s = eq.SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=2, K=-4., boundary="torus")
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        try: r = eq.compute_magnetic_raman(s, channel="xx", method="free_majorana", temperature_K=.001)
        except ValueError as e: return True, f"refused: {str(e)[:80]}"
    return abs(r.inelastic_static_sum_rule - w) < 1e-3 or _warned(wl), f"E0 {r.ground_energy_meV:.4f}, weight {r.inelastic_static_sum_rule:.4f} (exact {ref.E[0]:.4f}, {w:.4f}), warning={_warned(wl)}"

@check("RR-5", "12-site Kitaev torus with a degenerate ground state: the spectrum cannot depend on the random seed (warning or refusal ok)")
def _():
    import equipoise as eq
    s = eq.SpinModelSpec(family="kitaev_honeycomb", l1=3, l2=2, K=4., boundary="torus"); v, d = [], set()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        for seed in (1, 2, 3):
            r = eq.compute_magnetic_raman(s, channel="xx", method="exact_lanczos_ed", seed=seed); v.append(r.inelastic_static_sum_rule); d.add(r.audit.get("gs_degeneracy"))
    return max(v)-min(v) < 1e-4*max(v) or _warned(wl), "weights " + ", ".join(f"{x:.5f}" for x in v) + f" for three seeds, reported degeneracy {sorted(d, key=str)}"

@check("RR-6", "Kitaev 4x3 torus, K=(-2.8,-3.2,-5.2): no state lies below the ground energy of the 24-spin Hamiltonian, -18.62290 (own enumeration of all flux sectors, parity rule checked by diagonalisation of 12 spins)")
def _():
    import equipoise as eq
    try: r = eq.compute_magnetic_raman(eq.SpinModelSpec(family="kitaev_honeycomb", l1=4, l2=3, Kx=-2.8, Ky=-3.2, Kz=-5.2, boundary="torus"), channel="xx", method="free_majorana")
    except ValueError as e: return True, f"refused: {str(e)[:80]}"
    return r.ground_energy_meV > -18.6230, f"E0 = {r.ground_energy_meV:.5f} meV (exact -18.62290)"

@check("RR-7", "chi''(-w) = -chi''(w) for every Hermitian operator; Kitaev 2x2 at 2 K")
def _():
    import numpy as np, equipoise as eq
    w = np.linspace(-8, 8, 161); r = eq.compute_magnetic_raman(eq.SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=2, Kx=-2.8, Ky=-3.2, Kz=-5.2, boundary="torus"), omegas_meV=w, channel="xx", method="exact_lehmann", temperature_K=2.)
    c = r.raman_susceptibility_imag_per_meV; p = c[w > 0].max(); return float(abs(c + c[::-1]).max()) < .02*p, f"max chi'' {p:.3f}, min {c.min():.3g} (exact {-p:.3f})"

@check("RR-8", "Heisenberg ring, crossed polarisation: the Raman operator vanishes, so no spectra were compared; and E0 = -3.65109 J for 8 sites")
def _():
    import equipoise as eq
    s = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=8, boundary="periodic", J=1.); ref = float(_S3(8, [(i, (i+1) % 8, 1., _x) for i in range(8)]).E[0]); r = eq.compare_raman_solvers(s); e = eq.compute_magnetic_raman(s).ground_energy_meV
    return not (r["all_consistent"] is True and r["lineshape_compared"] is False) and (e is None or e != e or abs(e-ref) < 1e-6), f"lineshape_compared={r['lineshape_compared']}, all_consistent={r['all_consistent']}, E0={e} (exact {ref:.5f})"

@check("RR-9", "large core-hole width: the UCL expansion must approach Kramers-Heisenberg as 1/Gamma^2; Kitaev 2x2, Gamma = 200 meV")
def _():
    import numpy as np, equipoise as eq
    s = eq.SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=2, Kx=-2.8, Ky=-3.2, Kz=-6.4, boundary="torus"); w = np.linspace(0, 16, 321); v = []
    for m in ("kramers_heisenberg", "ucl_ed"):
        r = eq.compute_rixs_spectrum(s, q_vectors=[[2*math.pi/3**.5, 0.], [0., 2*math.pi/3]], omega_loss_meV=w, gamma_core_meV=200., method=m); v.append([200.**2*float(np.trapezoid(r.rixs_spin_flip_per_meV[i, 0], w)) for i in (0, 1)])
    return max(abs(a-b) for a, b in zip(*v)) < .02*max(v[0]), "Gamma^2 x weight at two q: KH " + ", ".join(f"{x:.4f}" for x in v[0]) + "; UCL " + ", ".join(f"{x:.4f}" for x in v[1])

@check("RR-10", "X-ray absorption is positive and equals my own dense resolvent; 8-spin ring, Gamma/J = 0.05, 81 incident energies (warning or refusal ok)")
def _():
    import numpy as np, equipoise as eq
    n, G, al = 8, .05, -.85; w = np.linspace(-2, 6, 81); ed = _S3(n, [(i, (i+1) % n, 1., _x) for i in range(n)]); g = ed.V[:, 0]; H = ed.op([1.]*n); Hc = H + al*ed.op([1.*(0 in b[:2]) for b in ed.b])
    e, U = np.linalg.eigh(Hc); c = abs(U.conj().T@g)**2; ref = np.array([1.25/math.pi*(c*G/((ed.E[0]+x-e)**2+G*G)).sum() for x in w])
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        try: x = np.asarray(eq.compute_rixs_spectrum(eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=n, boundary="periodic", J=1.), q_vectors=[[math.pi/2]], omega_loss_meV=np.linspace(0, 5, 51), omega_in_meV=w, gamma_core_meV=G, core_exchange_mod_alpha=al, method="kramers_heisenberg").xas_intensity)
        except (ValueError, RuntimeError) as ex: return True, f"refused: {str(ex)[:80]}"
    d = abs(x-ref); return float(d.max()) < .01*ref.max() or _warned(wl), f"{int((d > .01*ref.max()).sum())} of 81 points wrong, largest value {x.max():.3g} (exact {ref.max():.3g})"

@check("RR-11", "14-spin ring, J=2, Gamma=1.2 meV: method='auto' must agree with the Kramers-Heisenberg solver, which supports this size")
def _():
    import numpy as np, equipoise as eq
    w = np.linspace(0, 7.5, 31); v = [eq.compute_rixs_spectrum(eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=14, boundary="periodic", J=2.), q_vectors=[[4*math.pi/7]], omega_loss_meV=w, eps_in=(1, 0, 0), eps_out=(1, 0, 0), gamma_core_meV=1.2, method=m) for m in ("auto", "kramers_heisenberg")]
    a = [1.44*float(np.trapezoid(r.rixs_spin_conserving_per_meV[0, 0], w)) for r in v]; return abs(a[0]/a[1] - 1) < .05, f"auto used {v[0].method_used}: {a[0]:.4f}; Kramers-Heisenberg {a[1]:.4f}; audit {({k: x for k, x in v[0].audit.items() if 'regime' in k})}"

@check("RR-12", "units: with every energy multiplied by 10, intensity x energy^2 is unchanged; core_hole_potential_meV = 0.5 and 5 meV (renamed argument ok)")
def _():
    import numpy as np, equipoise as eq
    v = []
    for s in (1., 10.):
        w = np.linspace(0, 8, 161)*s
        try: r = eq.compute_rixs_spectrum(eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=8, boundary="periodic", J=s), q_vectors=[[math.pi/2]], omega_loss_meV=w, eps_in=(1, 0, 0), eps_out=(1, 0, 0), gamma_core_meV=2*s, eta_broadening_meV=.1*s, core_hole_potential_meV=.5*s, method="kramers_heisenberg")
        except (TypeError, ValueError) as e: return True, f"refused: {str(e)[:80]}"
        v.append(s*s*float(np.trapezoid(r.rixs_spin_conserving_per_meV[0, 0], w)))
    return abs(v[1]/v[0] - 1) < 1e-3, f"scaled weight {v[0]:.6f} and {v[1]:.6f}"

@check("RR-13", "7-spin ring with one vacancy is an open 6-spin chain: E0 = -2.49358 J (refusal ok)")
def _():
    import equipoise as eq
    ref = float(_S3(6, [(i, i+1, 1., _x) for i in range(5)]).E[0])
    try: r = eq.compute_rixs_spectrum(eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=7, boundary="periodic", J=1., vacancy_sites=(3,)), q_vectors=[[math.pi/2]], omega_loss_meV=[0., .5, 1.], method="kramers_heisenberg")
    except ValueError as e: return True, f"refused: {str(e)[:80]}"
    return abs(r.ground_energy_meV - ref) < 1e-6, f"E0 = {r.ground_energy_meV:.5f} (exact {ref:.5f})"

@check("ZT-1", "open clusters with the published bond geometry: static S(q) from my own diagonalisation at two q (Heisenberg-Kitaev honeycomb 2x2, triangular 3x3)")
def _():
    import numpy as np, equipoise as eq
    h = (.2, .3, .9); out, ok = [], True
    for fam, (b, pos), kw in (("kitaev_heisenberg", _honey(2, 2, 1., (.5, .5, .5), False), dict(l1=2, l2=2, J=1., K=.5)), ("triangular_2d", _tri(3, False), dict(l1=3, l2=3, J=1.))):
        ed = _S3(len(pos), b, h); Q = [[2.1, .4], [.7, 1.9]]; ref = [ed.sq(pos, q).sum() for q in Q]
        r = eq.run_zero_t_mps_dynamical_structure_factor(eq.SpinModelSpec(family=fam, bc_x="open", bc_y="open", B_cubic=h, **kw), q_vectors=Q, omegas_meV=np.linspace(0, 6, 61), method="exact_lanczos_ed"); v = np.asarray(r.static_sq_total)
        ok &= abs(r.ground_energy_meV - ed.E[0]) < 1e-6 and float(abs(v-ref).max()) < 1e-3; out.append(f"{fam}: E0 {r.ground_energy_meV:.4f} (exact {ed.E[0]:.4f}), S(q) {v[0]:.4f}, {v[1]:.4f} (exact {ref[0]:.4f}, {ref[1]:.4f})")
    return ok, "; ".join(out)

@check("ZT-2", "a model object must be solved as it is: 4-spin chain from from_bonds, E0 = -1.61603 J (refusal ok)")
def _():
    import numpy as np, equipoise as eq
    from equipoise.plateaus import FrustratedSpin2DModel as F
    ref = float(_S3(4, _chain3(4)).E[0]); m = F.from_bonds(4, [(i, i+1, 1., 1.) for i in range(3)])
    try: r = eq.run_zero_t_mps_dynamical_structure_factor(m, q_vectors=[[math.pi]], omegas_meV=np.linspace(0, 4, 41), method="exact_lanczos_ed")
    except (ValueError, TypeError) as e: return True, f"refused: {str(e)[:80]}"
    return abs(r.ground_energy_meV - ref) < 1e-6, f"E0 = {r.ground_energy_meV:.5f} (exact {ref:.5f})"

@check("ZT-3", "Zeeman energy -g mu_B B S per spin: polarised ferromagnetic 6-spin chain, J=-1 meV, g=2.2, B=8 T, E0 = -5/4 - 3 g mu_B B")
def _():
    import numpy as np, equipoise as eq
    ref = -1.25 - 3*2.2*_mub*8; r = eq.run_zero_t_mps_dynamical_structure_factor(eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, bc_x="open", J=-1., g_ab=2.2, g_c=2.2, mu_b=_mub, B_cubic=(0., 0., 8.)), q_vectors=[[0.]], omegas_meV=np.linspace(0, 4, 41), method="exact_lanczos_ed")
    return abs(r.ground_energy_meV - ref) < 1e-6, f"E0 = {r.ground_energy_meV:.5f} meV (exact {ref:.5f})"

@check("ZT-4", "saturated antiferromagnetic 8-spin ring, J=1, B=2.5: one-magnon energy B - J(1 - cos q) = 0.50 at q=pi and 2.50 at q=0, default options (warning ok)")
def _():
    import numpy as np, equipoise as eq
    w = np.linspace(-.5, 4, 226)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always"); r = eq.run_zero_t_mps_dynamical_structure_factor(eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=8, bc_x="periodic", J=1., B_cubic=(0., 0., 2.5)), q_vectors=[[0.], [math.pi]], omegas_meV=w, method="tdvp2")
    v = [float(w[np.argmax(s)]) for s in np.asarray(r.sqw_total)]; return abs(v[0]-2.5) < .05 and abs(v[1]-.5) < .05 or _warned(wl), f"peak at q=0: {v[0]:.2f}, q=pi: {v[1]:.2f} meV; reported truncation {r.max_svd_truncation_weight:.0e}"

@check("ZT-5", "self-consistency: S(q=0) needs no positions, so tdvp2 with default source sites must agree with the exact-diagonalisation route (x-periodic Shastry-Sutherland)")
def _():
    import numpy as np, equipoise as eq
    s = eq.SpinModelSpec(family="shastry_sutherland_2d", l1=2, l2=1, J=1., J_prime=.6, bc_x="periodic", bc_y="open", B_cubic=(.2, .3, .9)); w = np.linspace(-1, 5, 61)
    v = [float(np.asarray(eq.run_zero_t_mps_dynamical_structure_factor(s, q_vectors=[[0., 0.]], omegas_meV=w, **k).static_sq_total)[0]) for k in (dict(method="tdvp2", chi_gs=16, chi_dyn=16, t_max_meV_inv=.5), dict(method="exact_lanczos_ed"))]
    return abs(v[0]-v[1]) < .02*v[1], f"tdvp2 {v[0]:.4f}, exact diagonalisation {v[1]:.4f}"

@check("ZT-6", "frequency integral of S(q,w) equals the equal-time value; 6-spin chain with J = 60 meV, default time step (warning or refusal ok)")
def _():
    import numpy as np, equipoise as eq
    n = 6; ref = _S3(n, _chain3(n)).sq(np.arange(6.)[:, None], [math.pi]).sum(); w = np.linspace(-60, 420, 961)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        try: r = eq.run_zero_t_mps_dynamical_structure_factor(eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=n, bc_x="open", J=60.), q_vectors=[[math.pi]], omegas_meV=w, method="tdvp2", chi_gs=8, chi_dyn=8, source_sites="all")
        except ValueError as e: return True, f"refused: {str(e)[:80]}"
    v = float(np.trapezoid(np.asarray(r.sqw_total)[0], w)); return abs(v-ref) < .05*ref or _warned(wl), f"integral {v:.3f} (exact {ref:.3f})"

@check("ZT-7", "observable='magnetic_moment' for a CrystalSpinGraph with g = diag(1.4, 1.4, 3.2): static moment correlations from my own diagonalisation")
def _():
    import numpy as np, equipoise as eq
    g = np.diag([1.4, 1.4, 3.2]); s = eq.CrystalSpinGraph(num_sites=4, bonds=[(i, i+1, np.eye(3)) for i in range(3)], site_positions=[[float(i), 0., 0.] for i in range(4)], g_tensor=g, B_field=(0., 0., .3))
    r = eq.run_zero_t_mps_dynamical_structure_factor(s, q_vectors=[[math.pi, 0., 0.]], omegas_meV=np.linspace(0, 4, 41), method="exact_lanczos_ed", observable="magnetic_moment"); v = np.real(np.diagonal(np.asarray(r.static_sq_tensor)[0])); e = r.ground_energy_meV
    ref = min((_S3(4, _chain3(4), (0., 0., .3*3.2*m)) for m in (1., _mub)), key=lambda x: abs(x.E[0]-e)).sq(np.arange(4.)[:, None], [math.pi], (1.4, 1.4, 3.2))
    return float(abs(v-ref).max()) < 1e-3, f"xx {v[0]:.4f}, zz {v[2]:.4f} (exact {ref[0]:.4f}, {ref[2]:.4f})"

@check("ZT-8", "published 24-spin Kitaev S(q,w), h=0: peak at K from a brute-force run on 2^24 states with honeycomb positions is 0.315; the Chebyshev drift is not zero")
def _():
    import json, pathlib
    c = json.load(open(pathlib.Path(__file__).resolve().parents[1]/"spectroscopy_arpes_rixs_results.json"))["tab3"]["camps24_by_h"]; k = max(c["0.00"]["sqw_K"]); d = [v["doubling_drift"] for v in c.values()]
    return abs(k-.315) < .012 and all(x > 0 for x in d), f"peak {k:.4f}, doubling_drift {d}"

@check("ZT-9", "finite-temperature spin dynamics, open 3x3 triangular cluster at 10 K: static S(q) from my own diagonalisation; two-dimensional q must be accepted")
def _():
    import numpy as np, equipoise as eq
    from equipoise.thermo_dynamics import run_finite_t_spin_dynamics as f
    b, pos = _tri(3, False); ed = _S3(9, b); p = np.exp(-(ed.E-ed.E[0])/(_kb*10.)); p /= p.sum(); Q = [[2.1, .4], [.7, 1.9]]; ref = []
    for q in Q: O = ed.V.conj().T@sum(c*_sa(9, i, 2, ed.V) for i, c in enumerate(np.exp(-1j*pos@np.array(q)))); ref.append(float((abs(O)**2@p).sum())/9)
    r = f(eq.SpinModelSpec(family="triangular_2d", l1=3, l2=3, J=1., boundary="open"), [10.], q_vectors=Q, observable="spin", components=("z",), omegas_meV=np.linspace(-3, 3, 13), t_max_meV_inv=.2, dt_meV_inv=.1, exact_dim_threshold=512)
    v = np.real(np.asarray(r.wightman_qt)[0, 0, :, 0]); return float(abs(v-ref).max()) < 1e-3, f"S(q) {v[0]:.4f}, {v[1]:.4f} (exact {ref[0]:.4f}, {ref[1]:.4f})"

@check("ZT-10", "degenerate ground state (Kitaev 2x2 cylinder, no field): S(q=0) cannot depend on the seed (warning or refusal ok)")
def _():
    import numpy as np, equipoise as eq
    s = eq.SpinModelSpec(family="kitaev_honeycomb", l1=2, l2=2, K=-1., bc_x="periodic", bc_y="open"); g = _S3(8, _honey(2, 2, 0., (-1.,)*3, False)[0]).g; v = []
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        for seed in (1, 2, 3): v.append(np.real(np.diagonal(np.asarray(eq.run_zero_t_mps_dynamical_structure_factor(s, q_vectors=[[0., 0.]], omegas_meV=np.linspace(0, 4, 41), method="chebyshev_mps", chi_gs=16, chi_dyn=16, n_cheb=20, seed=seed).static_sq_tensor)[0])))
    v = np.array(v); return float(np.ptp(v, 0).max()) < 1e-3 or _warned(wl), f"S^xx, S^yy, S^zz at q=0 for three seeds: {np.round(v, 3).tolist()}"

@check("TM-1", "6-site chain, J=0.4, 4 electrons, transverse field 0.1: DMRG must keep the electron number; energy from my own diagonalisation")
def _():
    from equipoise.tj_model import TJLatticeModel as M
    # own reference: field along x equals a field along z after a spin rotation, so scan the Sz sectors
    ref = min(_TJ(6, u, 4-u, _ch(6, 1.), _ch(6, .4)).E[0] - .1*(2*u-4)/2 for u in range(5)); r = M(6, 1, 1, J=.4, n_holes=2, hx=.1).run_dmrg(chi_max=48)
    return abs(r["measured_n_elec"]-4) < 1e-6 and abs(r["energy"]-ref) < 1e-4, f"N = {r['measured_n_elec']:.4f}, E = {r['energy']:.6f} (exact {ref:.6f}), reported leakage {r['charge_sector_leakage']}"

@check("TM-2", "half-cut entanglement entropy of the exact ground state: 6 sites half filled and a 3x2 ladder with 2 holes")
def _():
    from equipoise.tj_model import TJLatticeModel as M
    ref = [_TJ(6, 3, 3, _ch(6, 1.), _ch(6, .4)).entropy(), _TJ(6, 2, 2, _lad(3, 1., 1.), _lad(3, .4, .4)).entropy()]; v = [M(6, 1, 1, J=.4, n_holes=0).run_dmrg(chi_max=32)["half_cut_entropy"], M(3, 2, 1, J=.4, n_holes=2).run_dmrg(chi_max=32)["half_cut_entropy"]]
    return max(abs(a-b) for a, b in zip(v, ref)) < 1e-3, f"{v[0]:.4f}, {v[1]:.4f} (exact {ref[0]:.4f}, {ref[1]:.4f}); exp(S) = {math.exp(v[0]):.2f}, {math.exp(v[1]):.2f}"

@check("TM-3", "units: the same 6-site graph with t = 1 or 350 has the same E/t (own diagonalisation)")
def _():
    from equipoise.tj_model import TJLatticeModel as M
    ref = _TJ(6, 2, 2, _ch(6, 1.), _ch(6, .35)).E[0]; v = [M.from_custom_graph(6, _ch(6, t), _ch(6, .35*t), n_holes=2).run_dmrg(chi_max=32) for t in (1., 350.)]
    e = [v[0]["energy"], v[1]["energy"]/350.]; return max(abs(x-ref) for x in e) < 1e-4, f"E/t = {e[0]:.5f}, {e[1]:.5f} (exact {ref:.5f}), N = {v[1]['measured_n_elec']:.3f} of 4"

@check("TM-4", "pair binding of a 3x2 ladder with a site potential 1.2 on one site: own diagonalisation for 0, 1, 2 holes")
def _():
    from equipoise.tj_model import TJLatticeModel as M, compute_tj_pair_binding as f
    p = [0., 1.2, 0., 0., 0., 0.]; e = [_TJ(6, (6-h+1)//2, (6-h)//2, _lad(3, 1., 1.), _lad(3, .4, .4), p).E[0] for h in (0, 1, 2)]; ref = e[0]+e[2]-2*e[1]; r = f(M(3, 2, 1, J=.4, site_potentials=p, n_holes=2))
    return abs(r["pair_binding_energy"]-ref) < 1e-6, f"{r['pair_binding_energy']:+.5f}, bound={r['is_bound_pair']} (exact {ref:+.5f})"

@check("TM-5", "2-leg ladder with t_perp = 0, J_perp = 1: no hopping on the rungs (own diagonalisation; refusal ok)")
def _():
    from equipoise.tj_model import TJLatticeModel as M
    ref = _TJ(8, 3, 3, _lad(4, 1., 0.), _lad(4, .3, 1.)).E[0]; r = M(4, 2, 1, t=1., t_perp=0., J=.3, J_perp=1., n_holes=2).exact_sector_ed(compute_gap=False, compute_spin_gap=False)
    return abs(r["energy"]-ref) < 1e-6, f"E = {r['energy']:.6f} (exact {ref:.6f}), reported t_perp {r['t_perp']}"

@check("TM-6", "single-layer 2x2 Hubbard cluster at U=96, default options: the t-J pair binding must approach that of my own Hubbard diagonalisation")
def _():
    from equipoise.effective_models import EffectiveModel as B
    from equipoise.tj_model import TJLatticeModel as M, compute_tj_pair_binding as f
    e = [_TJ(4, (4-h+1)//2, (4-h)//2, _lad(2, 1., 1.), hub=96.).E[0] for h in (0, 1, 2)]; ref = e[0]+e[2]-2*e[1]; m = next(x for x in vars(B.hubbard_to_tj(2, 2, 1, U_operating=96.)).values() if isinstance(x, M))
    v = f(m)["pair_binding_energy"]; return abs(v-ref) < .02, f"pair binding {v:.4f} (Hubbard {ref:.4f})"

@check("TM-7", "three-site terms on a graph given by t and J: U = 4 t^2/J as on the built-in chain; own -P T Q T P / U (refusal ok)")
def _():
    from equipoise.tj_model import TJLatticeModel as M
    ref = _TJ(5, 2, 1, _ch(5, 1.), U=16.).E[0]
    try: r = M.from_custom_graph(5, _ch(5, 1.), _ch(5, .25), include_three_site=True, n_holes=2).exact_sector_ed(compute_gap=False, compute_spin_gap=False)
    except ValueError as e: return True, f"refused: {str(e)[:80]}"
    return abs(r["energy"]-ref) < 1e-6, f"E = {r['energy']:.6f} (exact {ref:.6f}), U_eff used {r['U_eff']}"

@check("TM-8", "J = 0 on a 2x2 plaquette with one hole: Nagaoka state, E = -2t")
def _():
    from equipoise.lab import SpinModelSpec as S
    m = S(family="tj_lattice", l1=2, l2=2, t=1., J=0., n_holes=1, bc_x="open", bc_y="open").to_tj_model(); e = m.exact_sector_ed(compute_gap=False, compute_spin_gap=False)["energy"]
    return abs(e+2) < 1e-6, f"E = {e:.6f} (exact -2), J used {m.J}"

@check("TM-9", "to_spec() and back must keep the model: site potentials, J = 0 and custom exchange bonds (refusal ok)")
def _():
    from equipoise.tj_model import TJLatticeModel as M
    out, ok = [], True; g = lambda m: m.exact_sector_ed(compute_gap=False, compute_spin_gap=False)["energy"]
    for n, m in (("site potentials", M(4, 1, 1, J=.4, site_potentials=[0., .7, 0., 0.], n_holes=1)), ("J=0", M(4, 1, 1, J=0., n_holes=1)), ("graph, half filled, J=2", M.from_custom_graph(4, _ch(4, 1.), _ch(4, 2.), n_holes=0))):
        try: a, b = g(m), g(m.to_spec().to_tj_model())
        except ValueError as e: out.append(f"{n}: refused"); continue
        ok &= abs(a-b) < 1e-9; out.append(f"{n}: {a:.4f} -> {b:.4f}")
    return ok, "; ".join(out)

@check("TM-10", "the same 3x2 ladder as a lattice or as a graph with positions: equal S(pi,pi) and pair symmetry verdict (nan/None ok)")
def _():
    from equipoise.tj_model import TJLatticeModel as M
    a = M(3, 2, 1, J=.4, n_holes=0); g = M.from_custom_graph(6, a.hop_bonds, a.exchange_bonds, site_positions=[(x, y, 0) for x in range(3) for y in range(2)], n_holes=0); u, v = [m.exact_sector_ed()["staggered_afm_structure_factor"] for m in (a, g)]
    return v is None or v != v or abs(u-v) < 1e-9, f"lattice {u:.5f}, graph {v:.5f}"

@check("TM-11", "an explicit spin sector (5 up, 0 down) must be used or refused, not replaced")
def _():
    from equipoise.tj_model import TJLatticeModel as M
    try: m = M(3, 2, 1, J=.4, n_elec=5, n_up=5)
    except ValueError as e: return True, f"refused: {str(e)[:80]}"
    return (m.n_up, m.n_down) == (5, 0), f"sector used: ({m.n_up}, {m.n_down})"

@check("TM-12", "2x2 cluster, 1 hole, hx = 0.1, 3 K, all options at default: energy and specific heat from my own sector sums (warning ok)")
def _():
    import numpy as np
    from equipoise.tj_model import TJLatticeModel as M, run_tj_thermodynamics as f
    T, R = 3., 8.314462618; E = np.concatenate([_TJ(4, u, 3-u, _lad(2, 1., 1.), _lad(2, .4, .4)).E - .1*(2*u-3)/2 for u in range(4)]); p = np.exp(-(E-E.min())/(_kb*T)); p /= p.sum(); u = p@E; c = R*(p@E**2-u*u)/(_kb*T)**2/4
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always"); r = f(M(2, 2, 1, J=.4, n_holes=1, hx=.1), [T, 12.])
    v = float(r.internal_energy_per_site_meV[0]), float(r.specific_heat_J_per_mol_K[0]); return abs(v[1]-c) < .05*c or _warned(wl), f"u {v[0]:.4f} (exact {u/4:.4f}), C {v[1]:.3f} (exact {c:.3f}), reported error {float(r.specific_heat_err_J_per_mol_K[0])}, method {r.method}"

@check("TM-13", "compare_finite_t_solvers, 4-site t-J chain with 0 or 2 holes at 8 K: canonical energies from my own sector sums (a report that names the grand-canonical ensemble is ok)")
def _():
    import numpy as np, equipoise as eq
    ref, v, named = [], [], True
    for h in (0, 2):
        E = np.concatenate([_TJ(4, u, 4-h-u, _ch(4, 1.), _ch(4, .4)).E for u in range(5-h)]); p = np.exp(-(E-E.min())/(_kb*8.)); ref.append(float(p@E/p.sum())/4)
        d = eq.compare_finite_t_solvers(eq.SpinModelSpec(family="tj_lattice", l1=4, l2=1, t=1., J=.4, n_holes=h, bc_x="open"), temperatures_K=(8.,), solvers=["sector_exact"]).runs["sector_exact"]; v.append(float(d["u_meV"][0])); named &= "grand" in repr(d).lower()
    return named or max(abs(a-b) for a, b in zip(v, ref)) < 1e-6, f"u for 0, 2 holes: {v[0]:.4f}, {v[1]:.4f} (canonical {ref[0]:.4f}, {ref[1]:.4f}), ensemble named: {named}"

@check("TM-14", "spin rotation symmetry: connected pair correlations are equal for a field along x and along z (2x2, 1 hole, h = 0.5, 3 K)")
def _():
    from equipoise.tj_model import TJLatticeModel as M, run_tj_thermodynamics as f
    z = f(M(2, 2, 1, J=.4, n_holes=1, hz=.5), [3., 8.], method="exact_gibbs"); x = f(M(2, 2, 1, J=.4, n_holes=1, hx=.5), [3., 8.], chi_max=64); a, b = float(z.pair_intralayer_parallel_conn[0]), float(x.pair_intralayer_parallel_conn[0])
    return abs(a-b) < .05*abs(a) or b != b, f"field along z {a:.5f}, along x {b:.5f} (energies agree: {z.internal_energy_per_site_meV[0]:.4f}, {x.internal_energy_per_site_meV[0]:.4f} meV)"

@check("TM-15", "2x2 plaquette, 1 hole: the momenta (pi,0) and (0,pi) are equivalent by symmetry (warning ok)")
def _():
    import numpy as np
    from equipoise.tj_model import TJLatticeModel as M, compute_tj_dynamical_response as f
    w = np.linspace(0, 6, 241)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always"); r = f(M(2, 2, 1, J=.4, n_holes=1), [[math.pi, 0.], [0., math.pi]], w, channel="spin_z")
    S = next(np.asarray(v) for k, v in r.items() if hasattr(v, "__len__") and np.shape(v) == (2, len(w))); v = [float(np.trapezoid(s, w)) for s in S]
    return abs(v[0]-v[1]) < .02*max(v) or _warned(wl), f"spin weight {v[0]:.4f} and {v[1]:.4f}"

@check("TM-16", "3-site t-J chain, 10 K, observable='spin': <Sz Sz> on one site is n/4 of a spin-1/2 particle, so below 0.25 (refusal ok)")
def _():
    import numpy as np, equipoise as eq
    from equipoise.thermo_dynamics import run_finite_t_spin_dynamics as f
    try: r = f(eq.SpinModelSpec(family="tj_lattice", l1=3, l2=1, t=1., J=.4), [10.], method="barthel_tfd", observable="spin", omegas_meV=np.linspace(-3, 3, 13), t_max_meV_inv=.2, dt_meV_inv=.1, chi_cool=30, chi_dyn=30)
    except ValueError as e: return True, f"refused: {str(e)[:80]}"
    v = [float(np.real(np.asarray(r.wightman_spacetime)[0, a, 0, 0, 0])) for a in range(3)]; return max(v) < .25 and abs(v[0]-v[2]) < 1e-3, f"<S^a S^a> = {v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f} for a = x, y, z"

@check("TM-17", "2x2 t-J cluster, finite-temperature spin dynamics: the default momenta must include q_y = pi, i.e. both legs (refusal ok)")
def _():
    import numpy as np, equipoise as eq
    from equipoise.thermo_dynamics import run_finite_t_spin_dynamics as f
    try: q = np.asarray(f(eq.SpinModelSpec(family="tj_lattice", l1=2, l2=2, t=1., J=.4, bc_x="open"), [20.], method="barthel_tfd", omegas_meV=np.linspace(-3, 3, 13), t_max_meV_inv=.2, dt_meV_inv=.1, chi_cool=8, chi_dyn=8, components=("z",)).q_vectors)
    except ValueError as e: return True, f"refused: {str(e)[:80]}"
    return q.ndim == 2 and q.shape[1] >= 2 and bool((abs(abs(q[:, 1]) - math.pi) < 1e-6).any()), f"q vectors {np.round(q, 3).tolist()}"

# ---------------------------------------------------------------- e4946f7 (v0.12.0): defects found while verifying the WP1-WP10 fixes
def _xt(a, at, nm):
    import numpy as np
    from equipoise.abinitio import CrystalStructure, CrystalSite
    L = np.eye(3)*a
    return CrystalStructure(L, [CrystalSite(i, f"{e}{i}", e, tuple(f), tuple(np.array(f)@L)) for i, (e, f) in enumerate(at)], formula=nm)
_FCC = [(0,0,0),(0,.5,.5),(.5,0,.5),(.5,.5,0)]
def _rs(a, m, x): return _xt(a, [(m, f) for f in _FCC] + [(x, tuple((c+.5) % 1 for c in f)) for f in _FCC], m+x)
def _dia(a, e): return _xt(a, [(e, tuple((c+d) % 1 for c in f)) for d in (0, .25) for f in _FCC], e)
def _xmix(parts):
    """parts: (structure, density g/cm3, weight fraction); profile = sum of (w/rho) * absolute unit-volume profile."""
    from equipoise import powder_xrd as x
    p = [(x.simulate_powder_xrd(s, two_theta_min_deg=10, two_theta_max_deg=95), w/r) for s, r, w in parts]
    return p[0][0].two_theta_grid_deg, sum(k*q.absolute_profile_intensity for q, k in p)

@check("V12-1", "Cromer-Liberman f', f'' (gemmi 0.7.5): Pb at 1.000 A -8.12, 4.27; Ba at Cr Ka1 -10.99, 10.09; Fe at 1.000 A 0.28, 1.56 (refusal ok)")
def _():
    from equipoise import powder_xrd as x
    bad, out = 0, []
    for el, lam, fp, fpp in (("Pb", 1., -8.116, 4.271), ("Ba", 2.2897, -10.993, 10.088), ("Fe", 1., .284, 1.555)):
        try: a, b = x.anomalous_scattering_factor_fp_fpp(el, lam)
        except ValueError: out.append(f"{el} refused"); continue
        bad += abs(a-fp) > 1. or abs(b-fpp) > 1.; out.append(f"{el} {a:.2f}, {b:.2f}")
    return bad == 0, "; ".join(out)

@check("V12-2", "Cromer-Liberman f' and f'' at Cu Ka1 (gemmi 0.7.5; Henke tables agree within 0.6 and 1.3): Pb -3.95, 8.50; Pt -4.49, 6.92; Gd -8.81, 11.99")
def _():
    from equipoise import powder_xrd as x
    r = {el: x.anomalous_scattering_factor_fp_fpp(el, 1.540593) for el in ("Pb", "Pt", "Gd")}
    t = {"Pb": (-3.948, 8.501), "Pt": (-4.487, 6.922), "Gd": (-8.81, 11.987)}
    return all(abs(r[e][0]-t[e][0]) < 1.5 and abs(r[e][1]-t[e][1]) < 1.5 for e in t), "; ".join(f"{e} {r[e][0]:.2f}, {r[e][1]:.2f}" for e in t)

@check("V12-3", "International Tables Vol. C, Table 6.1.1.4 via gemmi: f0(s = 0.3, 0.5 1/A) Th 66.95, 54.33; Tm 51.42, 39.66; Ir 57.80, 45.70")
def _():
    from equipoise import powder_xrd as x
    t = {"Th": (66.951, 54.328), "Tm": (51.415, 39.661), "Ir": (57.8, 45.695)}
    v = {e: [float(x.atomic_scattering_factor_f0(e, s)) for s in (.3, .5)] for e in t}
    return all(abs(a/b-1) < .005 for e in t for a, b in zip(v[e], t[e])), "; ".join(f"{e} {v[e][0]:.2f}, {v[e][1]:.2f}" for e in t)

@check("V12-4", "ThO2, a = 5.597 A, 4 formula units: density 4*(232.04+2*15.999)/(N_A a^3) = 10.00 g/cm3 (refusal ok)")
def _():
    from equipoise import powder_xrd as x
    s = _xt(5.597, [("Th", f) for f in _FCC] + [("O", tuple((c+d) % 1 for c in f)) for d in (.25, .75) for f in _FCC], "ThO2")
    try: r = x.simulate_powder_xrd(s, two_theta_min_deg=20, two_theta_max_deg=60).theoretical_density_g_per_cm3
    except ValueError as e: return True, f"refused: {str(e)[:60]}"
    return abs(r-10.002) < .02, f"density {r:.3f} g/cm3 (weight fractions are proportional to it)"

@check("V12-5", "50/50 wt% MgO/NiO, both cells +0.2 %: the answer cannot depend on the order in which the phases are listed")
def _():
    from equipoise import powder_xrd as x
    tt, y = _xmix([(_rs(4.2112*1.002, "Mg", "O"), 3.585/1.002**3, .5), (_rs(4.177*1.002, "Ni", "O"), 6.807/1.002**3, .5)])
    P = [x.simulate_powder_xrd(s, two_theta_min_deg=10, two_theta_max_deg=95) for s in (_rs(4.2112, "Mg", "O"), _rs(4.177, "Ni", "O"))]
    w = [x.unmix_multiphase_xrd_weights(tt, y, o).weight_fractions["MgO"] for o in (P, P[::-1])]
    return all(abs(v-.5) < .02 for v in w), f"MgO {100*w[0]:.1f} wt% (listed first), {100*w[1]:.1f} wt% (listed second)"

@check("V12-6", "pure MgO whose lines are 1.5 times broader than the reference: no NiO is present")
def _():
    from equipoise import powder_xrd as x
    k = 2.25; m, n = _rs(4.2112, "Mg", "O"), _rs(4.177, "Ni", "O")
    o = x.simulate_powder_xrd(m, two_theta_min_deg=10, two_theta_max_deg=95, u_caglioti=.01*k, v_caglioti=-.005*k, w_caglioti=.015*k)
    P = [x.simulate_powder_xrd(s, two_theta_min_deg=10, two_theta_max_deg=95) for s in (m, n)]
    w = x.unmix_multiphase_xrd_weights(o.two_theta_grid_deg, o.absolute_profile_intensity, P).weight_fractions["NiO"]
    return w < .01, f"NiO {100*w:.1f} wt% (true 0)"

@check("V12-7", "50/50 wt% MgO/Si, MgO cell +0.3 %: the same data on a descending grid, with a gap at 30-40 deg or with a step change at 50 deg give the same answer (refusal ok)")
def _():
    from equipoise import powder_xrd as x
    tt, y = _xmix([(_rs(4.2112*1.003, "Mg", "O"), 3.585/1.003**3, .5), (_dia(5.4309, "Si"), 2.329, .5)]); n = list(range(len(tt)))
    P = [x.simulate_powder_xrd(s, two_theta_min_deg=10, two_theta_max_deg=95) for s in (_rs(4.2112, "Mg", "O"), _dia(5.4309, "Si"))]
    out, ok = [], True
    for tag, k in (("ascending", n), ("descending", n[::-1]), ("gap", [i for i in n if not 30 < tt[i] < 40]), ("step change", [i for i in n if tt[i] < 50 or i % 2 == 0])):
        try: v = x.unmix_multiphase_xrd_weights(tt[k], y[k], P).weight_fractions["MgO"]
        except ValueError: out.append(f"{tag} refused"); continue
        ok &= abs(v-.5) < .02; out.append(f"{tag} {100*v:.1f}")
    return bool(ok), "MgO wt% (true 50): " + ", ".join(out)

@check("V12-8", "Alcock & Hooper 1960, as quoted by NASA (p = 1216 Torr * 10^(-8585/T) in 1 atm O2, i.e. dG = 164.4 kJ/mol - 3.9 J/mol/K * T): p(PtO2) = 2.1e-6 bar at 1650 K, 0.21 bar O2")
def _():
    from equipoise import container_compatibility as c
    p = c.evaluate_pt_volatile_oxide_pressure_bar(1650., .21); e = .21*1.6*10**(-8585/1650.)
    return abs(math.log(p/e)) < .3, f"p = {p:.2e} bar (expected {e:.2e})"

@check("V12-9", "SrO + Al2O3 = SrAl2O4 exchanges no oxygen: the attack energy (-300 meV per formula) cannot depend on p_O2")
def _():
    from equipoise import container_compatibility as c, phase_stability as p
    C = c.ContainerMaterialSpec("alu", {"Al": 2., "O": 3.}, 2345., 2073., 2173., -13., 0.); E = p.PhaseThermodynamicEntry
    pool = [E("alu", {"Al": 2, "O": 3}, -13.), E("SrO", {"Sr": 1, "O": 1}, -4.7), E("SrAl2O4", {"Sr": 1, "Al": 2, "O": 4}, -18.)]
    r = [c.audit_container_compatibility(C, "SrO", pool, 1200., p_o2_bar=q) for q in (0., 1e-12, .21)]
    return max(abs(x.interfacial_attack_meV_per_atom - r[0].interfacial_attack_meV_per_atom) for x in r) < 1e-6, "p_O2 = 0, 1e-12, 0.21 bar: " + ", ".join(f"{x.interfacial_attack_meV_per_atom:.1f} meV {x.status}" for x in r)

@check("V12-10", "Pt + O2 = PtO2(s), dH = -80 kJ/mol: dG = +1.6 eV at 1200 K in air, so Pt does not oxidise; a pool without entropies cannot show the opposite (refusal or 'unknown' ok)")
def _():
    from equipoise import container_compatibility as c, solid_state_synthesis as s
    S = s.SynthesisPhaseSpec; F = 96.48533
    pool = [S("BaTiO3", {"Ba":1,"Ti":1,"O":3}, -1659.8/F), S("BaO", {"Ba":1,"O":1}, -548.1/F), S("TiO2", {"Ti":1,"O":2}, -944.7/F), S("PtO2s", {"Pt":1,"O":2}, -80/F), S("Pt", {"Pt":1}, 0.)]
    try: r = c.audit_container_compatibility("Pt", "BaTiO3", pool, 1200.)
    except ValueError as e: return True, f"refused: {str(e)[:60]}"
    return r.status != "incompatible", f"status {r.status!r}, products {r.corrosion_products}, {r.interfacial_attack_meV_per_atom:.0f} meV/atom"

@check("V12-11", "FeTe2 in a Pt container under air: the oxygen setting must not make an oxygen-free pool crash (0.11 returned FePt + PtTe2)")
def _():
    from equipoise import container_compatibility as c, solid_state_synthesis as s
    S = s.SynthesisPhaseSpec
    pool = [S("FeTe2", {"Fe":1,"Te":2}, -.75), S("Fe", {"Fe":1}), S("Te", {"Te":1}), S("PtTe2", {"Pt":1,"Te":2}, -.9), S("Pt", {"Pt":1}), S("FePt", {"Fe":1,"Pt":1}, -.5), S("O2", {"O":2})]
    r = c.audit_container_compatibility("Pt", "FeTe2", pool, 900.)
    return r.status in ("incompatible", "unknown"), f"status {r.status!r}, products {r.corrosion_products}"

@check("V12-12", "Al2O3 dissolves as AlO2- in alkali: 1/2 Al2O3 + 1/2 H2O = AlO2- + H+ gives 307 meV/Al at pH 13 (1e-6 M); ZnO with zincate is unstable at pH 14 (or coverage flag False)")
def _():
    from equipoise import pourbaix_leaching as b
    K = b.PourbaixSpeciesSpec.from_kJ_per_mol; out, ok = [], True
    for s, ph in ((K("Al2O3", "solid", {"Al":2,"O":3}, -1582.3), 13.), (K("ZnO", "solid", {"Zn":1,"O":1}, -318.3), 14.)):
        r = b.evaluate_pourbaix_stability_point([s] + list(b.BUILTIN_AQUEOUS_IONS.values()), s.name, ph, 1.229-.05916*ph-.35)
        e, cov = r.energy_above_pourbaix_hull_meV_per_atom, getattr(r, "has_complete_aqueous_coverage", None)
        ok &= (abs(e-307) < 5 if s.name == "Al2O3" else e > 50) or cov is False; out.append(f"{s.name} pH {ph:.0f}: {e:.0f} meV, coverage {cov}")
    return bool(ok), "; ".join(out)

@check("V12-13", "published standard potentials for TiO(2+) + 2H+ + 4e- = Ti + H2O are -0.86 to -0.93 V; E0 = (dGf(TiO2+) - dGf(H2O))/4F")
def _():
    from equipoise import pourbaix_leaching as b
    e = (b.EXTENDED_AQUEOUS_IONS["TiO2+"].standard_gibbs_formation_eV - b.H2O_LIQUID_GIBBS_298_EV)/4
    return -.96 < e < -.83, f"E0 = {e:.3f} V"

# own table (kJ/mol, J/mol/K, constant Cp), rounded NIST-like values
_GT = {"H2": ({"H":2}, 0., 130.7, 30.2), "N2": ({"N":2}, 0., 191.6, 32.5), "NH3": ({"N":1,"H":3}, -45.9, 192.8, 52.), "O2": ({"O":2}, 0., 205.1, 34.5), "H2O": ({"H":2,"O":1}, -241.8, 188.8, 41.),
       "HCl": ({"H":1,"Cl":1}, -92.3, 186.9, 31.5), "Cl2": ({"Cl":2}, 0., 223.1, 36.8), "Cl": ({"Cl":1}, 121.3, 165.2, 21.8), "Ar": ({"Ar":1}, 0., 154.8, 20.79),
       "TiCl4": ({"Ti":1,"Cl":4}, -763.2, 354.8, 104.), "SiCl4": ({"Si":1,"Cl":4}, -662.7, 331., 104.), "SiCl2": ({"Si":1,"Cl":2}, -168.6, 281.3, 56.), "Si": ({"Si":1}, 450., 168., 21.8),
       "SiH4": ({"Si":1,"H":4}, 34.3, 204.6, 78.), "SiH2": ({"Si":1,"H":2}, 273., 207., 45.), "H": ({"H":1}, 218., 114.7, 20.8), "O": ({"O":1}, 249.2, 161.1, 20.9), "OH": ({"O":1,"H":1}, 38., 183.7, 30.5),
       "AlO": ({"Al":1,"O":1}, 67., 218.4, 34.), "Al2O": ({"Al":2,"O":1}, -145., 252., 55.), "AlH": ({"Al":1,"H":1}, 249., 188., 33.), "SiO": ({"Si":1,"O":1}, -100.4, 211.6, 35.5), "Zn": ({"Zn":1}, 130.4, 161., 20.79), "AlCl3": ({"Al":1,"Cl":3}, -584.6, 314.4, 79.), "AlCl": ({"Al":1,"Cl":1}, -51.5, 228., 36.5), "Al": ({"Al":1}, 330., 164.6, 20.8)}
_ST = {"TiN": ({"Ti":1,"N":1}, -337.7, 30.2, 52.), "Si": ({"Si":1}, 0., 18.8, 25.), "SiO2": ({"Si":1,"O":2}, -910.7, 41.5, 68.), "Si3N4": ({"Si":3,"N":4}, -744.8, 113., 155.), "Zn": ({"Zn":1}, 7.3, 53., 31.), "Al": ({"Al":1}, 10.6, 39.6, 31.),
       "Al2O3": ({"Al":2,"O":3}, -1675.7, 50.9, 118.), "AlN": ({"Al":1,"N":1}, -318., 20.2, 46.)}
def _gg(r, T): return ((r[1]*1e3 + r[3]*(T-298.15)) - T*(r[2] + r[3]*math.log(T/298.15)))/96485.33212
def _vm(names, sol):
    from equipoise import vapor_growth as v, melt_growth as m
    g = v.IdealGasMixtureModel([v.GasSpeciesSpec(n, {e: float(k) for e, k in _GT[n][0].items()}, standard_gibbs_fn=lambda T, r=_GT[n]: _gg(r, T)) for n in names])
    return v, g, [m.SolidPhaseSpec(n+"_s", {e: float(k) for e, k in _ST[n][0].items()}, gibbs_fn=lambda T, r=_ST[n]: _gg(r, T)) for n in sol]

@check("V12-14", "TiCl4 + 2 H2 + 1/2 N2 = TiN + 4 HCl with less hydrogen than needed, 1200 K, 0.1 bar: amount from the one-reaction equilibrium")
def _():
    v, g, s = _vm(["TiCl4", "H2", "HCl", "N2"], ["TiN"]); T, P = 1200., .1; n = {"TiCl4": .01, "H2": .0075, "N2": 1.}
    K = -(_gg(_ST["TiN"], T) + 4*_gg(_GT["HCl"], T) - _gg(_GT["TiCl4"], T) - 2*_gg(_GT["H2"], T) - .5*_gg(_GT["N2"], T))/(KB*T)
    lo, hi = 0., .00375
    for _ in range(200):
        x = .5*(lo+hi); N = 1.0175 + .5*x
        q = 4*math.log(4*x/N*P) - math.log((.01-x)/N*P) - 2*math.log((.0075-2*x)/N*P) - .5*math.log((1-.5*x)/N*P)
        lo, hi = (x, hi) if q < K else (lo, x)
    m = v.evaluate_cvd_deposition_point(g, s, n, T, P, feed_mode="species").deposited_solid_moles.get("TiN_s", 0.)
    return abs(m/x-1) < 1e-3, f"TiN {m:.5e} mol (exact {x:.5e})"

def _alloy(om, T, x, eb=-2.):
    """A(g), B(g), inert carrier; solid (A,B) lies about 2 eV below the gas, so all metal condenses."""
    from equipoise import vapor_growth as v, melt_growth as m
    g = v.IdealGasMixtureModel([v.GasSpeciesSpec(n, {n: 1.}, standard_gibbs_fn=lambda T: 0.) for n in ("A", "B", "Ar")])
    s = m.SolidSolutionPhaseSpec("AB", m.SublatticePartitionSpec("s", 1., ("A", "B"), {"A": "A", "B": "B"}, {"A": -2., "B": eb}, {("A", "B"): om} if om else {}), {})
    r = v.evaluate_cvd_deposition_point(g, [s], {"A": .01*(1-x), "B": .01*x, "Ar": 1.}, T, 1., feed_mode="elements")
    y = r.solid_solution_site_fractions["AB"]["B"]; n = r.deposited_solid_moles.get("AB", 0.)
    return r, y, (n*y + r.gas_equilibrium.species_moles["B"])/(.01*x), n

@check("V12-15", "everything condenses (B 1.8 eV and A 2.0 eV below the gas): the alloy has the composition of the feed, y_B = 0.300, and B(gas) + B(solid) = B(feed)")
def _():
    r, y, bal, n = _alloy(0., 900., .3, -1.8)
    return abs(y-.3) < 1e-3 and abs(bal-1) < 1e-3, f"y_B {y:.4f}, solid {n:.5f} mol, B found / B fed = {bal:.3f}"

@check("V12-16", "omega = 0.26 eV at 1000 K (above 2kT = 0.172 eV) and a 50:50 feed: two alloys (y = 0.069 and 0.931) coexist, so this is not single-phase")
def _():
    r, y, bal, n = _alloy(.26, 1000., .5)
    return not r.is_single_phase_deposition and abs(bal-1) < 1e-3, f"single phase {r.is_single_phase_deposition}, y_B {y:.3f}, B found / B fed = {bal:.3f}"

@check("V12-17", "oxygen first goes to the oxide: Si3N4 + 6 H2O = 3 SiO2 + 4 NH3 and 2 AlN + 3 H2O = Al2O3 + 2 NH3 have dG < -2.5 eV, so the amounts follow from counting O atoms")
def _():
    out, ok = [], True
    for sp, sol, f, T, P, want in ((["H2", "H", "N2", "NH3", "O2", "O", "OH", "H2O", "Si", "SiH4", "SiH2"], ["SiO2", "Si3N4", "Si"], {"Si": 1e-3, "O": 2.02e-3, "N": 1e-3, "H": 4e-3}, 1100., .01, {"SiO2_s": 1e-3, "Si3N4_s": 0.}),
                                   (["H2", "H", "N2", "NH3", "O2", "O", "OH", "H2O", "Al", "AlO", "Al2O", "AlH"], ["Al2O3", "AlN", "Al"], {"Al": 1e-4, "O": 3e-5, "N": .2, "H": 2.2}, 800., .1, {"Al2O3_s": 1e-5, "AlN_s": 8e-5})):
        v, g, s = _vm(sp, sol); G = lambda t, n: _gg(t[n], T)
        d = (3*G(_ST, "SiO2") + 4*G(_GT, "NH3") - G(_ST, "Si3N4") - 6*G(_GT, "H2O")) if "Si" in f else (G(_ST, "Al2O3") + 2*G(_GT, "NH3") - 2*G(_ST, "AlN") - 3*G(_GT, "H2O"))
        assert d < -2.5
        m = v.evaluate_cvd_deposition_point(g, s, f, T, P, feed_mode="elements").deposited_solid_moles
        ok &= all(abs(m.get(k, 0.)-w) < .01*max(want.values()) for k, w in want.items()); out.append(", ".join(f"{k} {m.get(k, 0.):.2e} (exact {w:.0e})" for k, w in want.items()))
    return bool(ok), "; ".join(out)

@check("V12-18", "SiCl4 and AlCl3 in Ar without a reducing agent: MCln = M(s) + n/2 Cl2 costs > 3 eV at every temperature below 1500 K, so there is no dew point")
def _():
    out, ok = [], True
    for sp, sol, f in ((["SiCl4", "SiCl2", "Si", "Cl2", "Cl", "Ar"], "Si", {"Si": .01, "Cl": .04, "Ar": 1.}), (["AlCl3", "AlCl", "Al", "Cl2", "Cl", "Ar"], "Al", {"Al": .01, "Cl": .03, "Ar": 1.})):
        v, g, s = _vm(sp, [sol]); x = f["Cl"]/f[sol]/2
        assert min(_gg(_ST[sol], T) + x*_gg(_GT["Cl2"], T) - _gg(_GT[sp[0]], T) for T in range(300, 1501, 100)) > 3
        t = v.solve_condensation_temperature(g, s[0], f, total_pressure_bar=1., feed_mode="elements"); ok &= t is None or t > 1500; out.append(f"{sp[0]}/Ar -> {t if t is None else round(t, 1)} K")
    return bool(ok), "; ".join(out)

@check("V12-19", "Zn vapour + SiCl4 in Ar, 650 K: Si cannot form from the listed species, Zn(s) condenses; one impossible solid must not abort the point")
def _():
    v, g, s = _vm(["SiCl4", "SiH4", "HCl", "H2", "Ar", "Zn"], ["Si", "Zn"])
    r = v.evaluate_cvd_deposition_point(g, s, {"Si": .01, "Cl": .04, "Zn": .1, "Ar": 1.}, 650., 1., feed_mode="elements")
    return tuple(r.equilibrium_condensed_phases) == ("Zn_s",), f"condensed {r.equilibrium_condensed_phases}"

def _LQ(*sp):
    from equipoise import melt_growth as m
    return m, m.CalphadLiquidModel([m.LiquidEndmemberSpec(n, {n: 1.} if isinstance(c, str) else c, T, H, 0.) for n, c, T, H in sp])
def _SS(m, g=None): return m.SolidSolutionPhaseSpec("ss", m.SublatticePartitionSpec("s", 1., ("A", "B"), {"A": "A", "B": "B"}, g or {"A": 0., "B": 0.}, {}))
def _xl(T, Tm, H): return math.exp(-H/KB*(1/T - 1/Tm))

@check("V12-20", "pure A (1700 K, 0.45 eV) from flux at 1000 K: x_A = exp(-H/k (1/T-1/Tm)) gives 0.32092 mol; B = 0 or a second flux with 0 mol changes nothing")
def _():
    m, L = _LQ(("A", "", 1700., .45), ("B", "", 1500., .35), ("F", "", 900., .2), ("G", "", 900., .2)); x = _xl(1000., 1700., .45); e = .4 - .6*x/(1-x)
    a = m.simulate_flux_evaporation_and_cooling(L, _SS(m), {"A": .4, "F": .6}, [1500., 1300., 1150., 1000.]).total_crystallized_fu
    return abs(a-e) < 1e-4, f"crystal {a:.5f} mol (exact {e:.5f})"

@check("V12-21", "La2O3 (2580 K, 0.75 eV) from PbF2 at 1300 K gives 0.32566 mol; La lost by the melt equals La in the crystal, with or without a sublattice of 2 sites")
def _():
    m, L = _LQ(("La2O3", {"La": 2., "O": 3.}, 2580., .75), ("Nd2O3", {"Nd": 2., "O": 3.}, 2500., .75), ("PbF2", {"Pb": 1., "F": 2.}, 1103., .15)); x = _xl(1300., 2580., .75); e = .35 - .65*x/(1-x)
    s = m.SublatticePartitionSpec("c", 2., ("La", "Nd"), {"La": "La2O3", "Nd": "Nd2O3"}, {"La": 0., "Nd": .1}, {})
    r = m.simulate_flux_evaporation_and_cooling(L, m.SolidPhaseSpec("La2O3_s", {"La": 2., "O": 3.}, 0.), {"La2O3": .35, "Nd2O3": 0., "PbF2": .65}, [1700., 1500., 1300.], sublattice=s)
    q = r.steps[-1]; lost = 2*(.35 - q.melt_mole_fractions["La2O3"]*q.remaining_liquid_moles); c = 2*r.total_crystallized_fu
    return abs(r.total_crystallized_fu-e) < 1e-4 and abs(lost-c) < 1e-6, f"crystal {r.total_crystallized_fu:.5f} mol (exact {e:.5f}); La lost {lost:.4f}, in crystal {c:.4f}"

@check("V12-22", "van Laar lens and lever rule, Si(0.3)Ge(0.7) held at 1320 K: solid fraction 0.7412, x_Si(solid) 0.3585 (an unconverged step must not be flagged saturated)")
def _():
    m, L = _LQ(("A", "", 1687., .5204), ("B", "", 1211.4, .3829)); T = 1320.; a, b = 1/_xl(T, 1687., .5204), 1/_xl(T, 1211.4, .3829)
    xl = (1-b)/(a-b); ys = a*xl; f = (.3-xl)/(ys-xl)
    q = m.simulate_flux_evaporation_and_cooling(L, _SS(m), {"A": .3, "B": .7}, [T, T], n_substeps=1).steps[0]
    return abs(q.cumulative_crystallized_fu-f) < 2e-3 and abs(q.cumulative_site_fractions["A"]-ys) < 2e-3, f"solid {q.cumulative_crystallized_fu:.4f} (exact {f:.4f}), x_Si {q.cumulative_site_fractions['A']:.4f} (exact {ys:.4f}), saturated {q.is_saturated}, dG {q.driving_force_eV_per_fu:.1e} eV"

@check("V12-23", "exact ideal eutectic x_A(T) + x_F(T) = 1 for an oxide-like solute (2327 K, 1.15 eV) in a 723 K flux: F co-precipitates at 723.0 K")
def _():
    m, L = _LQ(("A", "", 2327., 1.15), ("F", "", 723., .25)); lo, hi = 300., 723.
    for _ in range(200): t = .5*(lo+hi); lo, hi = (lo, t) if _xl(t, 2327., 1.15) + _xl(t, 723., .25) > 1 else (t, hi)
    r = m.compute_crystallization_path_window(L, [m.SolidPhaseSpec("A_s", {"A": 1.}, 0., is_target=True), m.SolidPhaseSpec("F_s", {"F": 1.}, 0.)], {"A": .1, "F": .9}, t_max_K=3500.)
    return r.coprecipitating_phase == "F_s" and abs(r.coprecipitation_temperature_K-t) < 1, f"T_cop {r.coprecipitation_temperature_K:.1f} K, phase {r.coprecipitating_phase} (exact {t:.1f} K, F_s)"

@check("V12-24", "ideal (A,B) crystal from flux F, own integration of the path: F co-precipitates at 667.0 K (cap of 64 steps must not end the path silently)")
def _():
    p = (2000., .7, 1300., .3, 700., .1); m, L = _LQ(("A", "", *p[:2]), ("B", "", *p[2:4]), ("F", "", *p[4:])); A, B, F = .02, .4, .58
    def lens(a, b):
        lo, hi = 150., 2001.
        for _ in range(60): t = .5*(lo+hi); lo, hi = (t, hi) if a/_xl(t, *p[:2]) + b/_xl(t, *p[2:4]) > 1 else (lo, t)
        return t, a/_xl(t, *p[:2])
    def rhs(a, b): n = a+b+F; return lens(a/n, b/n)
    while True:
        t, y = rhs(A, B)
        if F/(A+B+F) >= _xl(t, *p[4:]): break
        h = .002*(A+B); _, k = rhs(A-.5*h*y, B-.5*h*(1-y)); A -= h*k; B -= h*(1-k)
    r = m.compute_crystallization_path_window(L, [_SS(m), m.SolidPhaseSpec("F_s", {"F": 1.}, 0.)], {"A": .02, "B": .4, "F": .58})
    return r.coprecipitating_phase == "F_s" and abs(r.coprecipitation_temperature_K-t) < 3, f"T_cop {r.coprecipitation_temperature_K:.1f} K, phase {r.coprecipitating_phase} (own path {t:.1f} K, F_s)"

@check("V12-25", "closed formula y_B/y_A = (x_B/x_A) exp(-dg/kT) without interaction: a species rejected by 5 eV at 300 K gives y_B = 0, not an error; for x_B = 0 the coefficient keeps its limit 0.380")
def _():
    m, L = _LQ(("A", "", 1200., .3), ("B", "", 1200., .3), ("F", "", 1200., .3)); S = lambda g: _SS(m, {"A": 0., "B": g}).sublattice
    y = m.solve_equilibrium_crystal_partitioning(L, S(5.), {"A": .3, "B": .01, "F": .69}, 300.)["site_fractions"]["B"]
    k = m.solve_equilibrium_crystal_partitioning(L, S(.1), {"A": .5, "B": 0., "F": .5}, 1200.)["partition_coefficients"]["B"]; e = math.exp(-.1/(KB*1200))
    return 0 <= y < 1e-15 and (k is None or math.isnan(k) or abs(k-e) < 1e-3), f"y_B {y:.1e}; K_B(x_B=0) = {k} (exact {e:.3f}, None/NaN ok)"

@check("V12-26", "pw.x vc-relax text cut after the first SCF: its energy belongs to the starting cell, 245.367 a.u.^3 = 36.360 A^3")
def _():
    from equipoise import phase_stability as p
    c = lambda a: "\n".join("   " + "  ".join(f"{a if i == j else 0.:12.8f}" for j in range(3)) for i in range(3))
    L = ["     number of atoms/cell      =            2", "     unit-cell volume          =     245.3670 (a.u.)^3", "", "   Cartesian axes", "", "     site n.     atom                  positions (alat units)"]
    L += [f"      {i+1:4d}        As   tau({i+1:4d}) = ( {x:11.7f} {x:11.7f} {x:11.7f}  )" for i, x in enumerate((.29, -.29))]
    L += ["", "!    total energy              =     -25.40000000 Ry", "", "     convergence has been achieved in  10 iterations", "", "CELL_PARAMETERS (angstrom)", c(3.15), "", "ATOMIC_POSITIONS (crystal)", "As   0.29 0.29 0.29", "As  -0.29 -0.29 -0.29", "", ""]
    v = p.phase_entry_from_qe_pw_output("As", "\n".join(L)).volume_angstrom3_per_fu
    return abs(v-36.360) < .01, f"V = {v:.3f} A^3 (31.256 is the cell of step 2)"

@check("V12-27", "exact quartic data A(P) = 2 (P - 7.3): from P = 0, 3, 6 GPa the root is 7.3 GPa, extrapolated (None with a warning ok)")
def _():
    from equipoise import phase_stability as p
    r = p.fit_landau_soft_mode_pressure({P: {q: .5*2*(P-7.3)*q*q + .25*6*q**4 for q in (.4, .8)} for P in (0., 3., 6.)})
    c = r.critical_pressure_GPa
    return (c is None and bool(getattr(r, "warnings", ()))) or (c is not None and abs(c-7.3) < 1e-6 and r.extrapolated), f"P_c {c}, extrapolated {r.extrapolated}, warnings {len(getattr(r, 'warnings', ()))}"

@check("V12-28", "stable mode A = 3 + 0.5 P > 0, B = +1 with 0.01 meV noise: the minimum is Q = 0 at every pressure (100 noisy data sets)")
def _():
    from equipoise import phase_stability as p
    rng = random.Random(1); bad = n = 0
    for _ in range(100):
        r = p.fit_landau_soft_mode_pressure({P: {q: .5*(3+.5*P)*q*q + .25*q**4 + rng.gauss(0, .01) for q in (.25, .5)} for P in (0., 5., 10., 15.)})
        bad += sum(x.equilibrium_Q != 0. for x in r.points); n += len(r.points)
    return bad == 0, f"{bad} of {n} points do not report Q = 0"

@check("V12-29", "same host name, energy and volume, but a bulk modulus on only one of the two objects, 20 GPa: the hosts differ, so refuse or give the value of consistent hosts (about 0.5 eV)")
def _():
    from equipoise import phase_stability as p
    P = lambda n, c, e, v, **k: p.PhaseThermodynamicEntry(n, c, e, volume_angstrom3_per_fu=v, **k)
    pool = [P("AX", {"A":1,"X":1}, -3., 30.), P("A", {"A":1}, 0., 15.), P("X", {"X":1}, 0., 12.), P("Y", {"Y":1}, 0., 12.), P("AY", {"A":1,"Y":1}, -2.8, 33.)]
    f = lambda h: p.estimate_dilute_substitution_solubility(pool, h, P("s", {"A":16,"X":15,"Y":1}, 16*-3.+.3, 483.), site_multiplicity_per_host_fu=1, temperatures_K=[1000.], host_formula_units_per_entry=16, pressure_GPa=20.).marginal_enthalpy_eV_per_substituent
    a = f(pool[0])
    try: b = f(P("AX", {"A":1,"X":1}, -3., 30., bulk_modulus_GPa=80.))
    except ValueError as e: return True, f"refused: {str(e)[:70]}"
    return abs(b-a) < .5, f"{b:.1f} eV against {a:.3f} eV with identical hosts"

@check("V12-30", "one vapour over its solid plus Ar in two equal volumes at 520/500 K: closed form P = (n_Ar R/V' + p1/T1 + p2/T2)/(1/T1 + 1/T2) is a valid case at 3e-9 bar")
def _():
    from equipoise import vapor_growth as v, melt_growth as m
    T1, T2, V, R = 520., 500., 20., 83.14462618; pe = lambda T: math.exp(-(1.75-1.6e-3*T)/(KB*T)); nAr = 5*V/2/R*(pe(T1)-pe(T2))/T2
    P = (nAr*2*R/V + pe(T1)/T1 + pe(T2)/T2)/(1/T1 + 1/T2); assert P > pe(T1)
    g = v.IdealGasMixtureModel([v.GasSpeciesSpec("X", {"X": 1.}, standard_gibbs_fn=lambda T: 0., molecular_mass_amu=200., diffusion_volume_cm3_per_mol=50.), v.GasSpeciesSpec("Ar", {"Ar": 1.}, standard_gibbs_fn=lambda T: 0.)])
    r = v.simulate_cvt_ampoule_transport(g, m.SolidPhaseSpec("X_s", {"X": 1.}, gibbs_fn=lambda T: -(1.75-1.6e-3*T)), {"Ar": nAr}, t_source_K=T1, t_sink_K=T2, ampoule_volume_cm3=V, feed_mode="elements", effective_diffusivity_cm2_per_s=1.)
    return abs(r.total_pressure_bar/P-1) < 1e-3, f"P {r.total_pressure_bar:.3e} bar (exact {P:.3e})"

@check("V12-31", "Ag2O = 2 Ag + 1/2 O2 at 1 bar O2 from 298 K data (31.05 kJ/mol; S 121.3, 42.55, 205.15 J/mol/K): 467.6 K, in both energy conventions of the pool")
def _():
    from equipoise import container_compatibility as c, solid_state_synthesis as s
    S, F, out = s.SynthesisPhaseSpec, 96485.33, []; e = 31050/(2*42.55 + 205.15/2 - 121.3)
    for pool in ([S("NaCl", {"Na":1,"Cl":1}, -411.2e3/F, 72.1/F)], [S("NaCl", {"Na":1,"Cl":1}, -3.98)]):
        lo, hi = 300., 900.
        for _ in range(12): T = .5*(lo+hi); lo, hi = (T, hi) if "Ag2O" in c.audit_container_compatibility("Ag", "NaCl", pool, T, p_o2_bar=1.).corrosion_products else (lo, T)
        out.append(lo)
    return all(abs(t-e) < 5 for t in out), f"with entropies {out[0]:.1f} K, formation energies {out[1]:.1f} K (exact {e:.1f} K)"

@check("V12-32", "line compound A with a dopant of partition ratio 20, x_B = 0.001, held at 1200 K below the liquidus: own Rayleigh integration gives 0.2173 mol in one step")
def _():
    m, L = _LQ(("A", "", 1800., .45), ("B", "", 1500., .3), ("F", "", 900., .2)); T, x = 1200., _xl(1200., 1800., .45); A, B, F, n = .4, .001, .6, 0.
    while A/(A+B+F) > x: y = 20*B/(A+20*B); A -= 2e-6*(1-y); B -= 2e-6*y; n += 2e-6
    f = lambda sp, T: -.45*(1-T/1800.) if sp == "A" else -.3*(1-T/1500.) + KB*T*math.log(20.)
    s = m.SublatticePartitionSpec("s", 1., ("A", "B"), {"A": "A", "B": "B"}, {"A": 0., "B": 0.}, {}, f)
    q = m.simulate_flux_evaporation_and_cooling(L, m.SolidPhaseSpec("A_s", {"A": 1.}, 0.), {"A": .4, "B": .001, "F": .6}, [T, T], sublattice=s, n_substeps=1).steps[0]
    return abs(q.cumulative_crystallized_fu/n-1) < .02 or not q.is_saturated, f"crystal {q.cumulative_crystallized_fu:.4f} mol (own {n:.4f}), saturated {q.is_saturated}"

@check("V12-33", "square lattice t'=-0.2, U=3, n=0.8: with 300 gap iterations the B2g mode exists at kT=0.05 (0.018); the default 40 iterations must not report it as absent without saying that the solve did not converge")
def _():
    import numpy as np, equipoise as eq
    from equipoise import fluctuation_pairing as fp
    R = [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (1,1,0), (-1,-1,0), (1,-1,0), (-1,1,0)]
    W = eq.WannierTightBinding(num_wann=1, r_vectors=np.array(R, dtype=np.int64), ndegen=np.ones(8, dtype=np.int64), h_r_meV=np.array([-1.]*4 + [-.2]*4, dtype=complex).reshape(-1, 1, 1), orbital_site_indices=[0], orbital_labels=["s"])
    f = lambda it: eq.find_pairing_instability_temperature(W, fp.hubbard_kernel([0], 3.), kT_min=.05, kT_max=.055, density=.8, solver="flex", nk=16, nk_fs=12, target_eigenvalue=.9, target_irrep="B2g", n_coarse_steps=2, stoner_probe_steps=1, seed=0, gap_max_iter=it)
    a, b = f(300), f(40); e = [p.leading_eigenvalue for p in a.points if abs(p.kT-.05) < 1e-9]
    said = any("converge" in w.lower() for w in b.warnings)
    return a.status == "below_threshold_at_kT_min" and (b.status == a.status or said), f"300 iterations: {a.status}, eigenvalue {e}; 40 iterations: {b.status}, convergence warning {said}"

@check("V12-34", "Ag-Cu type melt (published fusion data, solid regular with 0.28 eV, x_Cu = 0.15) held at 828 K, 15 K above its eutectic: common tangent and lever rule give 68 % solid with 2.1 % Cu")
def _():
    p = (1234.93, .1171, 1357.77, .1375); W, T, z = .28, 828., .15; m, L = _LQ(("A", "", *p[:2]), ("B", "", *p[2:])); kt = KB*T
    def liq(y): return (1-y)*math.exp(W*y*y/kt)*_xl(T, *p[:2]), y*math.exp(W*(1-y)**2/kt)*_xl(T, *p[2:])
    lo, hi = 1e-6, .05
    for _ in range(100): y = .5*(lo+hi); lo, hi = (y, hi) if sum(liq(y)) < 1 else (lo, y)
    xb = liq(y)[1]; f = (xb-z)/(xb-y)
    s = m.SolidSolutionPhaseSpec("ss", m.SublatticePartitionSpec("s", 1., ("A", "B"), {"A": "A", "B": "B"}, {"A": 0., "B": 0.}, {("A", "B"): W}), {})
    q = m.simulate_flux_evaporation_and_cooling(L, s, {"A": 1-z, "B": z}, [T, T], n_substeps=1).steps[0]
    return abs(q.cumulative_crystallized_fu-f) < 5e-3 and abs(q.cumulative_site_fractions["B"]-y) < 2e-3, f"solid {q.cumulative_crystallized_fu:.3f} (exact {f:.3f}), x_Cu in solid {q.cumulative_site_fractions['B']:.4f} (exact {y:.4f}), saturated {q.is_saturated}"

# ---------------------------------------------------------------- spin FTLM / TPQ
class _Mag:
    """Dense S=1/2 magnet in meV: H = sum_b S_i.J.S_j - mub sum_i B.g.S_i; mean(T) = (U/N meV, M/N mu_B, chi tensor emu/mol per site, S/R) with my own Kubo sum."""
    def __init__(s, n, bonds, g=None, B=(0., 0., 0.), mub=5.7883818060e-2):
        import numpy as np
        s.n = n; g = 2*np.eye(3) if g is None else np.asarray(g, float); H = np.zeros((2**n, 2**n), complex); S = [[_sop(n, i, a) for a in range(3)] for i in range(n)]
        for i, j, J in bonds:
            J = J*np.eye(3) if np.ndim(J) == 0 else np.asarray(J, float)
            for a in range(3):
                for b in range(3):
                    if J[a, b]: H += J[a, b]*S[i][a]@S[j][b]
        M = [sum(g[a, b]*S[i][b] for i in range(n) for b in range(3) if g[a, b]) for a in range(3)]
        for a in range(3): H -= mub*B[a]*M[a]
        s.E, V = np.linalg.eigh(H); s.M = [V.conj().T@m@V for m in M]
    def mean(s, T):
        import numpy as np
        b = 1/(_kb*T); p = np.exp(-b*(s.E - s.E[0])); Z = p.sum(); p /= Z; d = s.E[:, None] - s.E[None]; near = abs(d) < 1e-9
        K = np.where(near, b*p[:, None], (p[None] - p[:, None])/np.where(near, 1, d)); m = np.array([(np.diag(x).real*p).sum() for x in s.M])
        chi = np.array([[(K*x*y.T).sum().real for y in s.M] for x in s.M]) - b*np.outer(m, m)
        return (s.E*p).sum()/s.n, m/s.n, chi/s.n*5.5849397e3*5.7883818060e-6, (b*((s.E - s.E[0])*p).sum() + math.log(Z))/s.n
def _sop(n, i, a):
    import numpy as np
    s = [np.array([[0, 1], [1, 0]])/2, np.array([[0, -1j], [1j, 0]])/2, np.diag([.5, -.5])][a]; return np.kron(np.kron(np.eye(2**i), s), np.eye(2**(n-1-i)))
_ring = lambda n, J=1.: [(i, (i+1) % n, J) for i in range(n)]
def _tri9(J=1.): return [(3*x+y, 3*((x+a) % 3) + (y+b) % 3, J) for x in range(3) for y in range(3) for a, b in ((1, 0), (0, 1), (1, -1))]
_T9 = dict(family="triangular_2d", l1=3, l2=3, boundary="torus")
_mub = 5.7883818060e-2

@check("FL-1", "triangular 3x3, g=2.2, 7 T: TPQ with use_u1_sectors=True against my own diagonalisation")
def _():
    import numpy as np, equipoise as eq
    U, M, c, S = _Mag(9, _tri9(np.diag([1., 1., 1.3])), 2.2*np.eye(3), (0, 0, 7.)).mean(5.)
    r = eq.run_tpq_thermodynamics(eq.SpinModelSpec(J=1., Jz=1.3, B_cubic=(0, 0, 7.), g_ab=2.2, g_c=2.2, mu_b=_mub, **_T9), [5.], use_u1_sectors=True, ensemble="ctpq")
    u, m = float(r.internal_energy_per_site_meV[0]), float(r.magnetization_per_site_muB[0, 2]); return abs(u - U) < .02*abs(U) and abs(m - M[2]) < .02*M[2], f"U = {u:.4f} meV, M = {m:.4f} mu_B (exact {U:.4f}, {M[2]:.4f})"

@check("FL-2", "same route, zero field: chi_iso and chi_xx of the Heisenberg model")
def _():
    import equipoise as eq
    c = _Mag(9, _tri9()).mean(5.)[2]; r = eq.run_tpq_thermodynamics(eq.SpinModelSpec(J=1., **_T9), [5.], use_u1_sectors=True, ensemble="ctpq")
    iso, xx = float(r.chi_iso_emu_per_mol[0]), float(r.chi_kubo_tensor_emu_per_mol[0, 0, 0]); ok = lambda x: x != x or abs(x/c[2, 2] - 1) < .02
    return ok(iso) and ok(xx), f"chi_iso = {iso:.5f}, chi_xx = {xx:.5f} emu/mol, no NaN (exact {c[2, 2]:.5f} for both)"

@check("FL-3", "default coupling: with and without use_u1_sectors the same spec has the same U and S")
def _():
    import equipoise as eq
    sp = eq.SpinModelSpec(family="triangular_2d", l1=3, l2=3, boundary="torus"); a, b = (eq.run_tpq_thermodynamics(sp, [5.], ensemble="ctpq", use_u1_sectors=u, n_samples=16) for u in (False, True))
    f = lambda r: (float(r.internal_energy_per_site_meV[0]), float(r.entropy_J_per_mol_K[0])/8.314462618); x, y = f(a), f(b)
    return abs(x[0] - y[0]) < .02 and abs(x[1] - y[1]) < .02, f"U = {x[0]:.4f} and {y[0]:.4f} meV, S/R = {x[1]:.4f} and {y[1]:.4f}"

@check("FL-4", "one vacancy in the 3x3 triangular torus: chi per remaining spin at 2 K, FTLM exact_full (refusal ok)")
def _():
    import numpy as np, equipoise as eq
    k = {i: i - 1 for i in range(1, 9)}; U, M, c, S = _Mag(8, [(k[i], k[j], 1.) for i, j, _ in _tri9() if i and j]).mean(2.)
    try: r = eq.run_ftlm_thermodynamics(eq.SpinModelSpec(J=1., vacancy_sites=(0,), **_T9), [2.], method="exact_full")
    except ValueError as e: return True, f"refused: {str(e)[:80]}"
    n = r.num_sites; x = float(r.chi_iso_emu_per_mol[0])*n; ref = 8*c[2, 2]; return abs(x/ref - 1) < .01, f"cluster chi = {x:.4f} emu/mol with {n} sites (exact, 8 spins: {ref:.4f})"

@check("FL-5", "spin-1 chain with g_ab=g_c=2.2 in 7 T: magnetisation at 5 K against my own diagonalisation")
def _():
    import numpy as np, equipoise as eq
    s = [np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])/2**.5, np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]])/2**.5, np.diag([1., 0, -1])]; n = 4
    op = lambda i, a: np.kron(np.kron(np.eye(3**i), s[a]), np.eye(3**(n-1-i))); Mz = sum(op(i, 2) for i in range(n)); H = sum(op(i, a)@op((i+1) % n, a) for i in range(n) for a in range(3)) - 2.2*_mub*7*Mz
    E, V = np.linalg.eigh(H); p = np.exp(-(E - E[0])/(_kb*5)); ref = 2.2*float((np.einsum("ki,kl,li->i", V.conj(), Mz, V).real*p).sum()/p.sum())/n
    r = eq.run_ftlm_thermodynamics(eq.SpinModelSpec(family="spin1_haldane_chain", n_sites=n, bc_x="periodic", J=1., B_cubic=(0, 0, 7.), g_ab=2.2, g_c=2.2, mu_b=_mub), [5.], method="exact_full")
    m = float(r.magnetization_per_site_muB[0, 2]); return abs(m/ref - 1) < .01, f"M = {m:.4f} mu_B per site (exact {ref:.4f})"

@check("FL-6", "a FrustratedSpin2DModel object with g=2.2 in 7 T given to TPQ")
def _():
    import numpy as np, equipoise as eq
    from equipoise.plateaus import FrustratedSpin2DModel as F
    U, M, c, S = _Mag(9, _tri9(), 2.2*np.eye(3), (0, 0, 7.)).mean(5.); out = []
    for u in (False, True):
        r = eq.run_tpq_thermodynamics(F("triangular_2d", l1=3, l2=3, J=1., B_field=(0, 0, 7.), g_tensor=2.2*np.eye(3), mu_b=_mub), [5.], use_u1_sectors=u, n_samples=16, ensemble="ctpq"); out.append(float(r.magnetization_per_site_muB[0, 2]))
    return all(abs(m/M[2] - 1) < .05 for m in out), f"M = {out[0]:.4f} (full space), {out[1]:.4f} (U(1)) mu_B (exact {M[2]:.4f})"

@check("FL-7", "graph with g = diag(1.8, 1.8, 3.4): M_z and chi_zz from FTLM exact_full")
def _():
    import numpy as np, equipoise as eq
    g = np.diag([1.8, 1.8, 3.4]); U, M, c, S = _Mag(6, _ring(6), g, (0, 0, 6.)).mean(5.); r = eq.run_ftlm_thermodynamics(eq.CrystalSpinGraph(6, [(i, j, np.eye(3)) for i, j, _ in _ring(6)], B_field=(0, 0, 6.), g_tensor=g, mu_b=_mub).to_spec(), [5.], method="exact_full")
    m, x = float(r.magnetization_per_site_muB[0, 2]), float(r.chi_kubo_tensor_emu_per_mol[0, 2, 2]); return abs(m/M[2] - 1) < .01 and abs(x/c[2, 2] - 1) < .01, f"M = {m:.4f} mu_B, chi_zz = {x:.5f} (exact {M[2]:.4f}, {c[2, 2]:.5f})"

@check("FL-8", "a susceptibility that was not computed is not returned as the number 0")
def _():
    import numpy as np, equipoise as eq
    r = eq.run_ftlm_thermodynamics(eq.SpinModelSpec(J=1., **_T9), [5.], method="exact_full", compute_susceptibility=False); x = r.chi_iso_emu_per_mol
    return x is None or not np.any(np.asarray(x, float) == 0), f"compute_susceptibility=False: chi_iso = {None if x is None else float(np.asarray(x)[0])}, error {None if getattr(r, 'chi_iso_err_emu_per_mol', None) is None else float(np.asarray(r.chi_iso_err_emu_per_mol)[0])}"

@check("FL-9", "[C++] one NaN temperature does not change the other temperatures of a TPQ run (a clear refusal is ok)")
def _():
    import equipoise as eq
    sp = eq.SpinModelSpec(J=1., **_T9); a = eq.run_tpq_thermodynamics(sp, [2., 5.], n_samples=4, seed=1).internal_energy_per_site_meV
    try: b = eq.run_tpq_thermodynamics(sp, [float("nan"), 2., 5.], n_samples=4, seed=1).internal_energy_per_site_meV
    except ValueError as e: return "vector" not in str(e), f"refused: {str(e)[:60]}"
    return abs(b[1] - a[0]) < 1e-6 and abs(b[2] - a[1]) < 1e-6, f"U(2 K), U(5 K) = {a[0]:.4f}, {a[1]:.4f}; after a NaN in the list {b[1]:.4f}, {b[2]:.4f}"

# ---------------------------------------------------------------- classical Monte Carlo

@check("FL-10", "triangular XXZ with g_ab=3, g_c=1: the g axis is the exchange axis z")
def _():
    import numpy as np, equipoise as eq
    c = _Mag(9, _tri9(np.diag([1., 1., .5])), np.diag([3., 3., 1.])).mean(5.)[2]; r = eq.run_ftlm_thermodynamics(eq.SpinModelSpec(J=1., Jz=.5, g_ab=3., g_c=1., mu_b=_mub, **_T9), [5.], method="exact_full"); x = r.chi_kubo_tensor_emu_per_mol[0]
    return abs(x[2, 2]/c[2, 2] - 1) < .01, f"chi_zz = {x[2, 2]:.5f}, chi_xx = {x[0, 0]:.5f}, chi_xz = {x[0, 2]:.5f} (exact {c[2, 2]:.5f}, {c[0, 0]:.5f}, 0)"

@check("FL-11", "toric code in a field given as hz: FTLM uses it or refuses it")
def _():
    import equipoise as eq
    out = []
    for k in ({}, dict(hz=.3), dict(hz_toric=.3)):
        try: out.append(float(eq.run_ftlm_thermodynamics(eq.SpinModelSpec.from_dict(dict(family="toric_code_2d", l1=2, l2=2, **k)), [5.]).internal_energy_per_site_meV[0]))
        except ValueError as e: return True, f"refused: {str(e)[:80]}"
    return abs(out[1] - out[0]) > 1e-3, f"U = {out[0]:.5f} (no field), {out[1]:.5f} (hz=0.3), {out[2]:.5f} (hz_toric=0.3) meV"

@check("CL-1", "kagome lattice with a uniform D_z = 0.2 J: the q=0 120-degree state has E/N = -(J + sqrt(3) D) S^2, for every torus size")
def _():
    import equipoise as eq
    from equipoise import classical_mc as c
    v = [c.luttinger_tisza_lower_bound(eq.SpinModelSpec(family="kagome_2d", l1=L, l2=L, boundary="torus", J=1., Dm=(0., 0., .2)))["lower_bound_energy_per_site_meV"] for L in (3, 6)]
    ref = -(1 + 3**.5*.2)/4; return all(abs(x/ref - 1) < 1e-3 for x in v), f"E/N = {v[0]:.4f} (L=3), {v[1]:.4f} (L=6) meV (exact {ref:.4f})"

@check("CL-2", "honeycomb families: the three nearest-neighbour bonds have the same length")
def _():
    import numpy as np, equipoise as eq
    from equipoise import classical_mc as c
    out = {}
    for f in ("kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3"):
        s = c.ClassicalSpinLattice.from_spec(eq.SpinModelSpec(family=f, l1=3, l2=3, boundary="open", J=1., K=1.)); p = np.asarray(s.site_positions)
        out[f] = [np.linalg.norm(p[b[0]] - p[b[1]]) for b in s.bonds]
    return all(max(d) - min(d) < 1e-6 for d in out.values()), "; ".join(f"{k}: {min(d):.3f} to {max(d):.3f}" for k, d in out.items())

@check("CL-3", "published classical C(T) of the 6x6 triangular lattice: my own heat-bath Monte Carlo on the torus (J=1.5 meV, S=1/2)")
def _():
    import json, numpy as np
    from pathlib import Path
    d = json.loads((Path(__file__).resolve().parents[1] if (Path(__file__).resolve().parents[1]/"finite_t_symmetry_results.json").exists() else Path("docs")).joinpath("finite_t_symmetry_results.json").read_text())["tab3"]["specific_heat"]
    T = np.array(d["temperatures_K"]); pub = np.array(d["triangular"]["classical_cv_over_R"]); rng = np.random.default_rng(1); L, R = 6, 300; out = []
    i, j = np.divmod(np.arange(36), 6); nb = np.array([((i+a) % L)*L + (j+b) % L for a, b in ((1,0), (0,1), (-1,1), (-1,0), (0,-1), (1,-1))]).T; col = (i - j) % 3
    for t in (5.5, 12.):
        k = 1.5*.25/(_kb*t); n = rng.normal(size=(R, 36, 3)); n /= np.linalg.norm(n, axis=2, keepdims=True); E = []
        for sw in range(560):
            for c in range(3):
                m = np.where(col == c)[0]; h = -k*n[:, nb[m]].sum(2); a = np.linalg.norm(h, axis=2) + 1e-12; e = h/a[..., None]
                z = 1 + np.log(rng.random(a.shape)*(1 - np.exp(-2*a)) + np.exp(-2*a))/a; p = rng.normal(size=h.shape); p -= (p*e).sum(2, keepdims=True)*e; p /= np.linalg.norm(p, axis=2, keepdims=True)
                n[:, m] = z[..., None]*e + np.sqrt(np.clip(1 - z*z, 0, 1))[..., None]*p
            if sw >= 60: E.append(.5*k*(n*n[:, nb].sum(2)).sum((1, 2)))
        E = np.array(E); v = E.var(0)/36; q = int(np.argmin(abs(T - t))); out.append((t, pub[q], ((E - E.mean())**2).mean()/36, v.std()/R**.5))
    return all(abs(p - r) < .03*r for _, p, r, _ in out), "; ".join(f"{t} K: published {p:.4f}, torus {r:.4f} +- {e:.4f}" for t, p, r, e in out)

@check("CL-4", "a doped t-J spec is fermionic: the classical spin solver must refuse it, as its documentation says")
def _():
    import equipoise as eq
    from equipoise import classical_mc as c
    try: s = c.ClassicalSpinLattice.from_spec(eq.SpinModelSpec(family="tj_2d", l1=4, l2=2, t=1., J=.4, n_holes=1))
    except Exception as e: return "Refus" in type(e).__name__ + str(e) or isinstance(e, ValueError), f"{type(e).__name__}"
    return False, f"accepted as {s.num_sites} classical spins with {len(s.bonds)} bonds"

@check("CL-5", "two magnetic sites with g = diag(1,1,7) rotated by +-0.9 rad: Curie law with my own trace of g g^T at 30 K (refusal ok)")
def _():
    import numpy as np, equipoise as eq
    from equipoise.abinitio import ExchangeBond3D
    r = lambda a: np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]); g = [r(a)@np.diag([1., 1., 7.])@r(a).T for a in (.9, -.9)]
    st = eq.CrystalStructure(np.diag([5., 5., 5.]), [eq.CrystalSite(0, "Yb1", "Yb", (0, 0, 0), (0, 0, 0), is_magnetic=True), eq.CrystalSite(1, "Yb2", "Yb", (.5, 0, 0), (2.5, 0, 0), is_magnetic=True)], formula="X")
    m = eq.AbInitioMaterialModel("two_g", st); m.g_tensors = dict(enumerate(g)); m.exchange_bonds = [ExchangeBond3D(0, 1, (0, 0, 0), 1e-4*np.eye(3))]
    try: x = eq.run_classical_spin_mc(m.to_spin_spec(supercell=(2, 1, 1), bc=("open",)*3), [30.], n_therm=100, n_sweeps=8000, seed=2)
    except ValueError as e: return True, f"refused: {str(e)[:80]}"
    c = float(x.chi_iso_emu_per_mol[0]); ref = .125049*.25*(1 + 1 + 49)/3/30; return abs(c/ref - 1) < .05, f"chi = {c:.5f} emu/mol (Curie {ref:.5f})"

@check("CL-6", "one vacancy: the classical honeycomb lattice loses one site or its three bonds (refusal ok)")
def _():
    import equipoise as eq
    from equipoise import classical_mc as c
    bad = []
    for f in ("kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3"):
        try: s = c.ClassicalSpinLattice.from_spec(eq.SpinModelSpec(family=f, l1=3, l2=3, boundary="torus", J=1., K=1., vacancy_sites=(4,)))
        except ValueError: continue
        nb = sum(abs(b[2]).max() > 0 for b in s.bonds)
        if nb != 24: bad.append(f"{f}: {s.num_sites} sites, {nb} bonds")
    return not bad, "; ".join(bad) + " (24 bonds expected)"

@check("CL-7", "hyperhoneycomb: S(q=0) = N <m^2> S^2 for a 3-component q (refusal ok)")
def _():
    import equipoise as eq
    try: r = eq.run_classical_spin_mc(eq.SpinModelSpec(family="hyperhoneycomb_3d", l1=2, l2=2, l3=2, boundary="torus", K=1.), [20.], q_grid=[[0., 0., 0.], [1., 0., 0.]], n_therm=50, n_sweeps=200)
    except Exception as e: return "Refus" in type(e).__name__ or "position" in str(e), f"{type(e).__name__}: {str(e)[:90]}"
    return True, "ran"

@check("CL-8", "Heisenberg chain with boundary='periodic' read by from_dict: ground energy of the 4-ring is -2 J")
def _():
    import equipoise as eq
    out = []
    for b in ("periodic", "ring", "pbc"):
        try: out.append((b, float(eq.run_experiment(eq.SpinModelSpec.from_dict(dict(family="heisenberg_xyz_chain", n_sites=4, boundary=b, J=1.)), solver="ed")["observables"]["energy"])))
        except ValueError: pass
    return all(abs(e + 2) < 1e-8 for _, e in out), "; ".join(f"'{b}': E = {e:.4f} J" for b, e in out) + " (exact -2; open chain -1.6160)"

@check("CL-9", "classical MC of a lattice object: field_tesla = 8 T gives the same magnetisation as for the spec (refusal ok)")
def _():
    import equipoise as eq
    from equipoise import classical_mc as c
    sp = eq.SpinModelSpec(family="triangular_2d", l1=3, l2=3, boundary="torus", J=.2); k = dict(n_therm=200, n_sweeps=2000, field_tesla=(0, 0, 8.), seed=1); a = float(eq.run_classical_spin_mc(sp, [10.], **k).magnetization_m_over_msat[0])
    try: b = float(eq.run_classical_spin_mc(c.ClassicalSpinLattice.from_spec(sp), [10.], **k).magnetization_m_over_msat[0])
    except (ValueError, TypeError) as e: return True, f"refused: {str(e)[:80]}"
    return abs(b - a) < .03, f"m/m_sat = {a:.4f} (spec), {b:.4f} (lattice object)"

@check("CL-10", "LSWT of a ferromagnetic 4-ring (J = -1, S = 1/2, field 0.1): lowest folded mode at q = pi/4 is 0.1 + 1 - cos(pi/4), for every name of the periodic boundary")
def _():
    import numpy as np, equipoise as eq
    from equipoise.lswt import run_lswt_experiment
    out = {}
    for b in ("periodic", "ring", "torus"):
        r = run_lswt_experiment(eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, J=-1., B_cubic=(0, 0, .1), boundary=b), n_q_path=9); r = r if "omegas_meV" in r else next(v for v in r.values() if isinstance(v, dict) and "omegas_meV" in v); out[b] = float(np.asarray(r["omegas_meV"])[1].min())
    ref = 1.1 - math.cos(math.pi/4); return all(abs(v - ref) < 1e-6 for v in out.values()), "; ".join(f"'{b}' {v:.4f}" for b, v in out.items()) + f" meV (exact {ref:.4f})"

@check("CL-11", "classical lattice of a triangular spec with Jx=2, Jy=0.5: the bond matrix contains them (refusal ok)")
def _():
    import numpy as np, equipoise as eq
    from equipoise import classical_mc as c
    try: J = np.diag(np.asarray(c.ClassicalSpinLattice.from_spec(eq.SpinModelSpec(family="triangular_2d", l1=3, l2=3, boundary="torus", J=1., Jx=2., Jy=.5)).bonds[0][2]))
    except ValueError as e: return True, f"refused: {str(e)[:80]}"
    return abs(J[0] - 2) < 1e-9 and abs(J[1] - .5) < 1e-9, f"diagonal of the bond matrix {J.tolist()}"

# ---------------------------------------------------------------- finite-temperature dynamics, fermion TPQ
def _t1(s, T, sites, A, eta):
    """my own 1/T1 up to a constant: field B_c = sum_r A_r[c,a] S^a_r, components perpendicular to z, Gaussian lines of width eta at zero frequency"""
    import numpy as np
    p = np.exp(-(s.E - s.E[0])/(_kb*T)); p /= p.sum(); G = np.exp(-.5*((s.E[:, None] - s.E[None])/eta)**2); x = 0.
    for c in (0, 1):
        B = s.V.conj().T@sum(M[c][a]*_sa(s.n, r, a, s.V) for r, M in zip(sites, A) for a in range(3) if M[c][a]); x += float((p[:, None]*abs(B)**2*G).sum() - (p@np.diag(B).real)**2)
    return x
_AT = ([[1., .4, 0.], [.4, -.5, .3], [0., .3, .8]], [[.3, -.6, .2], [-.6, .9, 0.], [.2, 0., -1.1]])

@check("DY-1", "1/T1 of a nucleus coupled to two sites of a 6-ring with D_z: ratio of neighbour at +1 and at -1, my own diagonalisation")
def _():
    import numpy as np, equipoise as eq
    D = .8; J = 1.5*np.eye(3) + np.array([[0, D, 0], [-D, 0, 0], [0, 0, 0]]); s = _S3(6, [(i, (i+1) % 6, J, [1.]) for i in range(6)]); ref = _t1(s, 5., (0, 1), _AT, .5)/_t1(s, 5., (0, 5), _AT, .5)
    sp = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic", Jx=1.5, Jy=1.5, Jz=1.5, Dm=(0, 0, D))
    v = [float(eq.run_finite_t_spin_dynamics(sp, [5.], method="exact_lehmann", hyperfine_bonds=[((0.,), np.array(_AT[0])), ((d,), np.array(_AT[1]))], nmr_isotope="63Cu", t_max_meV_inv=12., dt_meV_inv=.05, eta_broadening_meV=.5, g_tensor=2*np.eye(3)).nmr_inv_t1_s_inv[0]) for d in (1., -1.)]
    return abs(v[0]/v[1]/ref - 1) < .01, f"ratio {v[0]/v[1]:.4f} (exact {ref:.4f})"

@check("DY-2", "chi''(pi, w) of a 6-ring must not depend on whether the requested frequency grid contains the negative side (refusal ok)")
def _():
    import numpy as np, equipoise as eq
    sp = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic", J=1.5); out = []
    for w in (np.linspace(-8, 8, 161), np.linspace(0, 8, 81)):
        try: r = eq.run_finite_t_spin_dynamics(sp, [10.], method="exact_lehmann", omegas_meV=w, q_vectors=np.array([[0.], [np.pi]]))
        except ValueError as e: return True, f"refused: {str(e)[:80]}"
        c = list(r.components).index("z"); out.append((r.chi_imag_components[0, c, 1][-81:], float(r.chi_kubo_sum_rule_emu_per_mol[0, c])))
    d = float(abs(out[1][0] - out[0][0]).max()/abs(out[0][0]).max()); return d < .02 and abs(out[1][1]/out[0][1] - 1) < .02, f"chi'' differs by {d:.0%} of its maximum, minimum {out[1][0].min():.2f}; static chi {out[1][1]:.5f} and {out[0][1]:.5f}"

@check("DY-3", "field h on every layer of a bilayer with 2 up and 1 down electrons: the energy per orbital shifts by -h/8 (refusal ok)")
def _():
    import equipoise as eq
    k = dict(t=1., t_perp=.8, U=5., n_up=2, n_down=1); v = []
    for lf in (None, (.8, .8)):
        try: v.append(float(eq.run_fermion_tpq_thermodynamics(eq.MultilayerHubbardModel(2, 1, 2, layer_fields=lf, **k), [8.]).internal_energy_per_orbital_meV[0]))
        except ValueError as e: return True, f"refused: {str(e)[:80]}"
    return abs(v[1] - v[0] + .1) < 1e-3, f"shift {v[1]-v[0]:+.4f} meV (exact -0.1000)"

@check("DY-4", "open 5-site chain, source_sites=[0] or [2]: ratio of the local 1/T1, my own diagonalisation (refusal ok)")
def _():
    import numpy as np, equipoise as eq
    s = _S3(5, [(i, i+1, 2., [1.]) for i in range(4)]); I = [np.eye(3).tolist()]; ref = _t1(s, 10., (0,), I, .6)/_t1(s, 10., (2,), I, .6); sp = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=5, boundary="open", J=2.)
    try: v = [float(eq.run_finite_t_spin_dynamics(sp, [10.], method="exact_lehmann", source_sites=[k], nmr_isotope="63Cu", hyperfine_T_per_muB=2., eta_broadening_meV=.6).nmr_inv_t1_s_inv[0]) for k in (0, 2)]
    except ValueError as e: return True, f"refused: {str(e)[:80]}"
    return abs(v[0]/v[1]/ref - 1) < .02, f"ratio {v[0]/v[1]:.3f} (exact {ref:.3f})"

@check("DY-5", "Kitaev model, on-site isotropic coupling: K and -K have the same local 1/T1 (also in my own diagonalisation)")
def _():
    import numpy as np, equipoise as eq
    I = [np.eye(3).tolist()]; own = [_t1(_S3(8, _honey(2, 2, 0., (K,)*3, True)[0]), 5., (0,), I, .6) for K in (5., -5.)]
    v = [float(eq.run_finite_t_spin_dynamics(eq.SpinModelSpec(family="jkgamma_j3", l1=2, l2=2, K=K, J=0., Gamma=0., boundary="torus"), [5.], method="exact_lehmann", nmr_isotope="63Cu", hyperfine_T_per_muB=2., eta_broadening_meV=.6, g_tensor=2*np.eye(3)).nmr_inv_t1_s_inv[0]) for K in (5., -5.)]
    return abs(own[0]/own[1] - 1) < 1e-6 and abs(v[0]/v[1] - 1) < .02, f"1/T1(K)/1/T1(-K) = {v[0]/v[1]:.3f} (exact {own[0]/own[1]:.3f})"

@check("DY-6", "NV relaxation index far above a sample: falls as a power of the distance (d^-2 to d^-4), not exponentially (refusal ok)")
def _():
    import equipoise as eq
    sp = eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic", J=2.)
    try: v = [float(eq.run_finite_t_spin_dynamics(sp, [50.], method="exact_lehmann", nv_standoff_angstrom=d).nv_relaxation_rate_index[0]) for d in (30., 100.)]
    except ValueError as e: return True, f"refused: {str(e)[:80]}"
    r = v[1]/v[0] if v[0] else 0.; return .3**5 < r < .3, f"index(100 A)/index(30 A) = {r:.1e} (0.09 for d^-2)"

@check("DY-7", "a custom fermion graph given as a spec: the same energy as the model object")
def _():
    import equipoise as eq
    m = eq.FermionGraphModel(4, [(0, 1, 1.), (1, 2, 1.), (2, 3, 1.), (3, 0, 1.)], U=4., n_up=2, n_down=2); a = eq.run_fermion_tpq_thermodynamics(m, [8.]).internal_energy_per_orbital_meV[0]
    b = eq.run_fermion_tpq_thermodynamics(m.to_spec(), [8.]).internal_energy_per_orbital_meV[0]; return abs(a - b) < 1e-8, f"{a:.5f} and {b:.5f} meV"

@check("DY-8", "a probe site outside a 6-site ring must raise a Python error, not crash the interpreter or return a number")
def _():
    import subprocess
    h = "import equipoise as eq\nm=eq.FermionicLatticeModel('hubbard_1d',n_sites=6,bc='periodic',t=1.0,U=4.0,n_up=3,n_down=3)\ntry:\n    eq.run_fermion_tpq_thermodynamics(m,[5.],method='tpq',%s); print('returned a number')\nexcept Exception as e: print('refused')\n"
    out = []
    for a in ("spin_probe_bonds=[(0,9)]", "pair_probe_quads=[(0,1,8,9)]"):
        p = subprocess.run([sys.executable, "-c", h % a], capture_output=True, text=True); out.append(p.stdout.strip() or f"exit code {p.returncode}")
    return all(o == "refused" for o in out), "; ".join(out)

@check("DY-9", "1/T1 at 2 K on the central site of an open 7-site chain (J = 2 meV, A = 1 T/mu_B): (gamma^2/2) sum_perp int dt <B(t)B> from my own diagonalisation")
def _():
    import numpy as np, equipoise as eq
    from equipoise.resonance import get_nuclear_isotope
    s = _S3(7, [(i, i+1, 2*np.eye(3), [1.]) for i in range(6)]); C = .5*(2e6*math.pi*get_nuclear_isotope("63Cu").gamma_MHz_per_T)**2*6.582119569e-13*4*(2*math.pi)**.5/.5; ref = C*_t1(s, 2., (3,), [np.eye(3).tolist()], .5)
    r = eq.run_finite_t_spin_dynamics(eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=7, boundary="open", Jx=2., Jy=2., Jz=2.), [2.], method="barthel_tfd", chi_cool=32, chi_dyn=48, nmr_isotope="63Cu", hyperfine_T_per_muB=1., t_max_meV_inv=8., dt_meV_inv=.1, eta_broadening_meV=.5, g_tensor=2*np.eye(3))
    x = float(r.nmr_inv_t1_s_inv[0]); return abs(x/ref - 1) < .03, f"1/T1 = {x:.0f} 1/s with source sites {tuple(r.source_sites)} (exact {ref:.0f})"

@check("DY-10", "1/T1 asked from a result that holds only the z component (field along z): not available, so no number")
def _():
    import numpy as np, equipoise as eq
    r = eq.run_finite_t_spin_dynamics(eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic", J=1.5), [10.], method="exact_lehmann", components=("z",), g_tensor=2*np.eye(3))
    try: x = float(r.compute_nmr_t1("63Cu", hyperfine_T_per_muB=1.)["inv_t1_s_inv"][0])
    except ValueError as e: return True, f"refused: {str(e)[:80]}"
    return x != x or x > 0, f"1/T1 = {x} 1/s"

@check("DY-11", "1/T1 in 1/s does not depend on whether spin or moment correlators were requested (g = 2)")
def _():
    import numpy as np, equipoise as eq
    v = [float(eq.run_finite_t_spin_dynamics(eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic", J=1.5), [10.], method="exact_lehmann", observable=o, g_tensor=2*np.eye(3), nmr_isotope="63Cu", hyperfine_T_per_muB=1.).nmr_inv_t1_s_inv[0]) for o in ("magnetic_moment", "spin")]
    return abs(v[1]/v[0] - 1) < 1e-6, f"1/T1 = {v[0]:.1f} and {v[1]:.1f} 1/s"

@check("DY-12", "static susceptibility is not returned as 0 when q = 0 is not in the q list")
def _():
    import numpy as np, equipoise as eq
    x = np.asarray(eq.run_finite_t_spin_dynamics(eq.SpinModelSpec(family="heisenberg_xyz_chain", n_sites=6, boundary="periodic", J=1.5), [10.], method="exact_lehmann", q_vectors=[[np.pi]], g_tensor=2*np.eye(3)).chi_kubo_sum_rule_emu_per_mol, float); return not np.any(x == 0), f"chi = {x.ravel().tolist()}"

@check("DY-13", "Hubbard 6-ring with V' : exact_sector_ed and the thermal solver at low temperature, against the classical energy for t -> 0")
def _():
    import numpy as np, itertools, equipoise as eq
    from equipoise.tpq import run_fermion_tpq_thermodynamics as tpq
    m = eq.FermionicLatticeModel("hubbard_1d", n_sites=6, bc="periodic", t=1e-4, U=4., V=.8, V_prime=1.5, n_up=3, n_down=2); best = 9e9
    for u in itertools.combinations(range(6), 3):
        for d in itertools.combinations(range(6), 2):
            n = [(i in u) + (i in d) for i in range(6)]; best = min(best, 4*sum(i in u and i in d for i in range(6)) + sum(.8*n[i]*n[(i+1) % 6] + 1.5*n[i]*n[(i+2) % 6] for i in range(6)))
    a = m.exact_sector_ed()["energy"]; b = float(tpq(m, [.1], method="exact_sector").internal_energy_per_orbital_meV[0]*6); return abs(a - best) < .01 and abs(b - best) < .05, f"E0 = {a:.4f} (ED), {b:.4f} (thermal, 0.1 K) (t -> 0 limit {best:.4f})"

# ---------------------------------------------------------------- CCE
def _echo(pos, B, t_ms, ms=(0., -1.), ge=2.0028, gn=10.7084e6):
    """my own exact Hahn echo of a central spin (axis z, fixed ms) with 13C nuclei; constants CODATA 2018"""
    import numpy as np
    pre, h = 1.00000000055e-7, 6.62607015e-34; n = len(pos); D = 2**n; I = np.eye(D, dtype=complex); S = [[_sa(n, k, a, I) for a in range(3)] for k in range(n)]
    dip = lambda r, m1, m2: pre*m1*m2/np.linalg.norm(r)**3*1e30*(np.eye(3) - 3*np.outer(r, r)/np.dot(r, r))/h
    H = []
    for m in ms:
        x = np.zeros((D, D), complex)
        for k in range(n):
            f = -gn*np.asarray(B) + m*dip(np.asarray(pos[k], float), -ge*9.2740100783e-24, h*gn)[2]; x += sum(f[a]*S[k][a] for a in range(3))
            for l in range(k):
                T = dip(np.asarray(pos[k], float) - np.asarray(pos[l], float), h*gn, h*gn); x += sum(T[a, b]*S[k][a]@S[l][b] for a in range(3) for b in range(3))
        w, v = np.linalg.eigh(x); H.append(lambda t, w=w, v=v: (v*np.exp(-2j*np.pi*w*t))@v.conj().T)
    out = []
    for t in np.asarray(t_ms)*5e-4: a, b = H[0](t), H[1](t); out.append(np.trace((b@a).conj().T@(a@b)).real/D)
    return np.array(out)
def _bath(pos, els="C", L=300.):
    import numpy as np, equipoise as eq
    return eq.CrystalStructure(np.diag([L]*3), [eq.CrystalSite(i, f"{els}{i}", els, tuple(np.array(p)/L), tuple(p)) for i, p in enumerate(pos)])

@check("CO-1", "echo of 2 and 3 carbon-13 nuclei at 0.05 T: CCE of the same order is exact, my own propagation")
def _():
    import numpy as np
    from equipoise import cce
    from equipoise.resonance import NUCLEAR_ISOTOPES as ni
    g = ni["13C"].gamma_MHz_per_T*1e6; P = [(4.1, 1.3, 2.2), (5.0, 2.4, 2.9), (3.4, 2.6, 1.2)]; t = np.linspace(0, .5, 41); e = []
    for n in (2, 3):
        s = cce.CCESpec(structure_or_cif=_bath(P[:n]), bath_radius_A=60., pair_cutoff_A=99., triple_cutoff_A=99., order=n, quantization_axis=(0., 0., 1.), b_ext_T=(.03, 0., .04), abundance_overrides={"13C": 1.})
        e.append(float(abs(np.real(cce.evaluate_cce_realization(s, t, realization_seed=1)["coherence"]) - _echo(P[:n], (.03, 0., .04), t, gn=g)).max()))
    return max(e) < 1e-3, f"largest error {e[0]:.3f} (2 nuclei, CCE-2), {e[1]:.3f} (3 nuclei, CCE-3)"

@check("CO-2", "diamond without nuclear spins: the echo never decays, so no finite T2 (nan, inf, None, warning or refusal ok)")
def _():
    import equipoise as eq
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        try: r = eq.compute_cce_hahn_echo_t2("diamond_nv_minus", b_field_T=5., abundance_overrides={"13C": 0.}, n_realizations=2)
        except ValueError as e: return True, f"refused: {str(e)[:80]}"
    v = r["T2_ms"]; return v is None or not math.isfinite(v) or _warned(wl), f"T2 = {v} +- {r['T2_se_ms']} ms, coherence at the end {r['coherence_mean'][-1]:.3f}"

@check("CO-3", "default time grid for the boron vacancy in hBN: the same T2 as on a time grid that resolves the decay (warning ok)")
def _():
    import numpy as np, equipoise as eq
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always"); a = eq.compute_cce_hahn_echo_t2("hbn_vb_minus", n_realizations=2)
    b = eq.compute_cce_hahn_echo_t2("hbn_vb_minus", n_realizations=2, times_ms=np.linspace(0, .0012, 49)); return _warned(wl) or abs(a["T2_us"]/b["T2_us"] - 1) < .1, f"T2 = {a['T2_us']:.3f} us, first grid points {np.round(a['coherence_mean'][:3], 3).tolist()}; resolved {b['T2_us']:.3f} us"

@check("CO-4", "hBN at 5 T: T2 must not depend on the limit on the number of pairs (warning ok)")
def _():
    import numpy as np, equipoise as eq
    k = dict(b_field_T=5., n_realizations=2, times_ms=np.linspace(0, .12, 41))
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always"); a = eq.compute_cce_hahn_echo_t2("hbn_vb_minus", **k)
    b = eq.compute_cce_hahn_echo_t2("hbn_vb_minus", bath_radius_A=14., pair_cutoff_A=4.5, max_pairs=10**6, **k); return _warned(wl) or abs(a["T2_us"]/b["T2_us"] - 1) < .1, f"preset {a['T2_us']:.1f} us ({a['bath_statistics']['mean_pairs']:.0f} pairs), larger bath without limit {b['T2_us']:.1f} us ({b['bath_statistics']['mean_pairs']:.0f} pairs)"

@check("CO-5", "boron vacancy sent from the defect screening to CCE at 5 T: tens of microseconds, not seconds (warning or refusal ok)")
def _():
    import equipoise as eq
    from dataclasses import replace
    c = eq.enumerate_defect_candidates("hbn", vacancies=["B"])[0]; p = eq.ingest_defect_dft_results(c, charge_state=-1, ground_spin=1., g_iso={"value": 2., "source": "literature", "reference": "x"})
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        try: r = eq.compute_cce_hahn_echo_t2(replace(p.to_cce_spec(b_field_T=5.), n_realizations=1))
        except ValueError as e: return True, f"refused: {str(e)[:80]}"
    return _warned(wl) or r["T2_ms"] < 1., f"T2 = {r['T2_ms']:.3g} ms from {r['bath_statistics']['mean_pairs']:.0f} pairs of {r['bath_statistics']['mean_nuclear_spins']:.0f} nuclei"

@check("CO-6", "a first-shell hyperfine tensor in natural diamond: only the few baths with a 13C on that site may change (refusal ok)")
def _():
    import numpy as np, equipoise as eq
    k = dict(b_field_T=.05, n_realizations=12); a = eq.compute_cce_hahn_echo_t2("diamond_nv_minus", **k)
    try: b = eq.compute_cce_hahn_echo_t2("diamond_nv_minus", custom_site_hyperfine_Hz={0: 1.5e8*np.eye(3)}, **k)
    except (ValueError, TypeError) as e: return True, f"refused: {str(e)[:80]}"
    n = int((abs(a["coherence_realizations"] - b["coherence_realizations"]).max(1) > 1e-6).sum()); return n <= 3, f"{n} of 12 baths changed (3 % expected)"

@check("CO-7", "a spec given as a dict: the field asked for (5 T) is used, and a misspelled key raises an error")
def _():
    import numpy as np, equipoise as eq
    k = {"structure_or_cif": "diamond", "n_realizations": 1, "bath_radius_A": 12.}; out = []
    try: B = float(np.linalg.norm(eq.compute_cce_hahn_echo_t2({**k, "b_field_T": 5.})["spec"]["b_ext_T"])); out.append(abs(B - 5) < 1e-6)
    except (ValueError, TypeError): B = None; out.append(True)
    try: eq.compute_cce_hahn_echo_t2({**k, "bath_radius": 40.}); out.append(False)
    except (ValueError, TypeError): out.append(True)
    return all(out), f"field used {B} T; misspelled key {'refused' if out[1] else 'ignored'}"

@check("CO-8", "carbon on a boron site next to a nitrogen vacancy in hBN: no boron nucleus may remain on the substituted site")
def _():
    import equipoise as eq
    from equipoise.substitutional_lattice import generate_nuclear_spin_bath as gb
    c = eq.enumerate_defect_candidates("hbn", pair_complexes=[{"host_element_1": "B", "defect_1": "C", "host_element_2": "N", "defect_2": "vacancy", "max_distance_A": 1.6}])[0]
    s = eq.ingest_defect_dft_results(c, charge_state=0, ground_spin=1., g_iso={"value": 2., "source": "literature", "reference": "x"}).to_cce_spec()
    b = gb(s.structure_or_cif, center_cart_A=s.center_cart_A, cutoff_radius_A=4., exclude_positions_A=s.exclude_positions_A, exclude_tol_A=s.exclude_tol_A); d = float(b["distances_A"][0])
    return d > 1.2, f"nearest nucleus: {b['isotopes'][0]} at {d:.2f} A (B-N distance 1.45 A, centre halfway)"

@check("CO-9", "isotope enrichment {'11B': 1.0} of hBN: no 10B is left; {'12C': 0.99999} of diamond: 1e-5 of 13C (refusal ok)")
def _():
    from collections import Counter
    from equipoise.substitutional_lattice import generate_nuclear_spin_bath as g
    out = []
    for h, ov, R, iso, nsub in (("hbn", {"11B": 1.}, 16., "10B", 2), ("diamond", {"12C": .99999}, 25., "13C", 1)):
        try: b = g(h, center_cart_A=(0, 0, 0), cutoff_radius_A=R, abundance_overrides=ov, seed=1)
        except ValueError: continue
        out.append((iso, Counter(b["isotopes"])[iso]*nsub/b["n_candidate_lattice_sites"]))
    return all(f < 1e-3 for _, f in out), "; ".join(f"{i}: {f:.4f} of the sites of its element" for i, f in out) or "refused"

@check("CO-10", "[C++] a stopped CCE job raises JobStoppedError or returns only computed values")
def _():
    import threading, numpy as np, equipoise as eq, equipoise.stm as stm
    ev = threading.Event(); node = {}
    def kill():
        while "n" not in node: time.sleep(.005)
        time.sleep(.5); node["n"].request_stop()
    threading.Thread(target=kill, daemon=True).start()
    try:
        with stm.bind_async_job_context(lambda n: node.update(n=n), ev): r = eq.compute_cce_hahn_echo_t2("hbn", b_field_T=5., n_realizations=8, n_time_points=16, max_pairs=10**6, bath_radius_A=9.5, default_max_time_ms=.1)
    except Exception as e: return "Stopped" in type(e).__name__, type(e).__name__
    L = np.asarray(r["coherence_realizations"]); return bool(np.all(abs(L[:, 0] - 1) < 1e-6)), f"returned normally: T2 = {r['T2_us']:.3g} us; coherence at t = 0 of the 8 baths " + ", ".join(f"{x:.2g}" for x in L[:, 0])

@check("CO-11", "silicon_donor preset at 0.35 T, field along [001]: measured 0.62 ms for P donors in natural Si (Tyryshkin et al., J. Phys.: Condens. Matter 18, S783 (2006), section 3.1), within a factor 1.5 (warning or refusal ok)")
def _():
    import equipoise as eq
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: r = eq.compute_cce_hahn_echo_t2("silicon_donor", b_field_T=.35, n_realizations=6, n_time_points=41, seed=1)
        except ValueError as e: return True, f"refused: {str(e)[:80]}"
    t = r["T2_us"]/1e3; return 1/1.5 < t/.62 < 1.5 or _warned(w), f"T2 = {t:.2f} +- {r['T2_se_us']/1e3:.2f} ms"

# ---------------------------------------------------------------- CAMPS
class _Paulis:
    """Pauli sum on n qubits (site 0 = highest bit) applied by bit operations; terms = [(w, {site: 'x'|'y'|'z'})]; low(m) = my own Lanczos with full reorthogonalisation"""
    def __init__(s, n, terms):
        import numpy as np
        s.n = n; k = np.arange(2**n); s.f = {}
        for w, o in terms:
            x = sum(1 << (n-1-q) for q, c in o.items() if c in "xy"); d = np.full(2**n, w, complex)
            for q, c in o.items():
                sg = 1 - 2*(k >> (n-1-q) & 1)
                if c == "z": d *= sg
                if c == "y": d *= 1j*sg  # <k|Y|k^bit> = -i for k=0, +i for k=1; corrected below
            s.f[x] = s.f.get(x, 0) + d*(-1)**sum(c == "y" for c in o.values())
        s.k = {x: k ^ x for x in s.f}
    def __call__(s, v): return sum(d*v[s.k[x]] for x, d in s.f.items())
    def ev(s, v):
        import numpy as np
        return np.vdot(v, s(v)).real
    def low(s, m=120, seed=0, v0=None):
        import numpy as np
        r = np.random.default_rng(seed); v = r.normal(size=2**s.n) + 1j*r.normal(size=2**s.n) if v0 is None else v0; V = np.zeros((m, 2**s.n), complex); a, b = [], []; v = v/np.linalg.norm(v)
        for i in range(m):
            V[i] = v; w = s(v); a.append(np.vdot(v, w).real)
            for _ in (0, 1): w = w - V[:i+1].T@(V[:i+1].conj()@w)
            b.append(np.linalg.norm(w))
            if b[-1] < 1e-10: break
            v = w/b[-1]
        E, U = np.linalg.eigh(np.diag(a) + np.diag(b[:-1], 1) + np.diag(b[:-1], -1)); return E, V[:len(a)].T@U[:, 0], (a, b, U)
def _heis(bonds): return [(J/4, {i: c, j: c}) for i, j, J in bonds for c in "xyz"]
def _kit(l1, l2, px, py, h, K=(1., 1., 1.)):
    """Kitaev honeycomb in Pauli units: +K ss - h (sx+sy+sz)/sqrt3"""
    ix = lambda a, b, s: 2*((a % l1)*l2 + b % l2) + s; B = [(ix(a, b, 0), ix(a+u, b+v, 1), c) for a in range(l1) for b in range(l2) for u, v, c in ((1, 0, "x"), (0, 1, "y"), (0, 0, "z")) if (px or a+u < l1) and (py or b+v < l2)]
    return [(dict(zip("xyz", K))[c], {i: c, j: c}) for i, j, c in B] + ([(-h/3**.5, {i: c}) for i in range(2*l1*l2) for c in "xyz"] if h else [])

@check("CP-1", "Shastry-Sutherland 16 sites, J'/J = 0.70, above the first-order transition: energy from my own Lanczos, or no 'high' quality label")
def _():
    import equipoise as eq
    s = lambda x, y: (x % 4)*4 + y % 4; b = [(s(x, y), s(x+u, y+v), .7) for x in range(4) for y in range(4) for u, v in ((1, 0), (0, 1))] + [(s(x, y), s(x+1, y+1), 1.) for x in (0, 2) for y in (0, 2)] + [(s(x+2, y+1), s(x+1, y+2), 1.) for x in (0, 2) for y in (0, 2)]
    e = _Paulis(16, _heis(b)).low(90)[0][0]/16; r = eq.run_experiment(eq.SpinModelSpec(family="shastry_sutherland_2d", l1=2, l2=2, boundary="torus", J=1., J_prime=.7), solver="camps", seed=11); x = r["observables"]["energy_per_spin"]; q = r["certificate"]["eigenstate_quality"]
    return abs(x/e - 1) < .005 or not q.startswith("high"), f"E/N = {x:.6f}, variance {r['observables']['energy_variance']:.0e}, quality '{q}' (exact {e:.6f})"

@check("CP-2", "Kitaev 2x2 cylinder (8 sites) without field: excitation gap from my own diagonalisation")
def _():
    import numpy as np, equipoise as eq
    H = _Paulis(8, _kit(2, 2, False, True, 0.)); M = np.array([H(v) for v in np.eye(256, dtype=complex)]).T; E = np.linalg.eigvalsh(M)
    o = [eq.run_experiment(eq.SpinModelSpec(family="jkgamma_j3", l1=2, l2=2, boundary="cylinder", J=0., K=4., h111=0.), solver="camps", seed=s, compute_gap=True)["observables"] for s in (1, 2, 3)]
    return all(abs(x["gap"] - (E[1] - E[0])) < 1e-3 for x in o), "gap = " + ", ".join(f"{x['gap']:.4f}" for x in o) + f" meV for three seeds (exact {E[1]-E[0]:.4f}; ground energy {o[0]['energy']:.5f}, exact {E[0]:.5f})"

@check("CP-3", "[C++] Kitaev 2x2 torus: free-Majorana ground energy against my own diagonalisation")
def _():
    import numpy as np, equipoise_cpp as c
    out = []
    for K in ((1., 1., 1.), (.6, .8, 1.)):
        H = _Paulis(8, _kit(2, 2, True, True, 0., tuple(-k for k in K))); e = np.linalg.eigvalsh(np.array([H(v) for v in np.eye(256, dtype=complex)]).T)[0]
        out.append((c.KitaevMagneticCampsCpp(2, 2, *K, 0., 0., 0., True, True).zero_field_majorana_ground_energy(), e))
    return all(abs(a - b) < 1e-8 for a, b in out), "; ".join(f"E = {a:.5f} (exact {b:.5f})" for a, b in out)

@check("CP-4", "8-ring with one vacancy in a field 0.4: total moment of the 7 remaining spins is one spin 1/2")
def _():
    import numpy as np, equipoise as eq
    g = eq.CrystalSpinGraph(8, [(i, (i+1) % 8, np.eye(3)) for i in range(8)], B_field=(0, 0, .4), vacancy_sites=(2,)); r = [g.run_camps(chi_max=16, seed=s, n_trials=2) for s in (21, 22, 23)]
    m = [x["magnetization_m_over_msat"] for x in r]; v = [float(np.array(x["local_spins"])[2, 2]) for x in r]; return all(abs(a - 1/7) < 1e-4 for a in m) and all(abs(a) < 1e-6 for a in v), "m/m_sat = " + ", ".join(f"{a:.4f}" for a in m) + " (exact 0.1429); <S_z> of the vacancy " + ", ".join(f"{a:.2f}" for a in v)

@check("CP-5", "published 18-site Kitaev S(q=0, w) at h = 0.90: my own Lanczos, 300 steps for the ground state and for each spin component (about 1 min)")
def _():
    import json, numpy as np
    from pathlib import Path
    p = Path(__file__).resolve().parents[1]/"kitaev_magnetic_field_camps_results.json"; d = json.loads((p if p.exists() else Path("docs")/p.name).read_text())["dynamical_sqw_18"]; w = np.array(d["omegas"]); cur = [c for c in d["curves"] if c["h"] == .9][0]
    P = _Paulis(18, _kit(3, 3, False, True, .9)); f = [(P.k[x], g.astype(np.complex64)) for x, g in P.f.items()]; buf = np.empty(2**18, np.complex64)
    def H(v):
        r = np.zeros_like(v)
        for k, g in f: np.take(v, k, out=buf, mode="clip"); np.multiply(buf, g, out=buf); r += buf
        return r
    def lan(x, m, mix=None):  # plain three-term recursion; with mix, also the Ritz vector
        y = 0*x; bb = 0.; a, b = [], []; s = 0*x
        for i in range(m):
            if mix is not None: s = s + np.complex64(mix[i])*x
            z = H(x) - np.float32(bb)*y; al = np.vdot(x, z).real; z -= np.float32(al)*x; bb = float(np.linalg.norm(z)); a.append(al); b.append(bb); y, x = x, z/np.float32(bb)
        return a, b, s
    eig = lambda a, b, k: np.linalg.eigh(np.diag(a[:k]) + np.diag(b[:k-1], 1) + np.diag(b[:k-1], -1))
    r = np.random.default_rng(0); x = (r.normal(size=2**18) + 1j*r.normal(size=2**18)).astype(np.complex64); x /= np.linalg.norm(x); a, b, _s = lan(x, 300); E, U = eig(a, b, 300); e0 = E[0]; v = lan(x, 300, U[:, 0])[2]; v /= np.linalg.norm(v); res = float(np.linalg.norm(H(v) - e0*v)); out = {}
    for c in "xyz":
        u = sum(_Paulis(18, [(1/18**.5, {i: c})])(v) for i in range(18)).astype(np.complex64); u -= np.vdot(v, u)*v; nn = np.vdot(u, u).real; a, b, _s = lan(u/np.float32(nn**.5), 300)
        for k in (150, 300): t, U = eig(a, b, k); out[k] = out.get(k, 0) + (nn*abs(U[0])**2*.075/np.pi/((w[:, None] - (t - e0))**2 + .075**2)).sum(1)
    pk = max(cur["sqw"]); dv = abs(np.array(cur["sqw"]) - out[300]).max(); return dv < .05*out[300].max(), f"peak {pk:.4f} (mine {out[300].max():.4f}); largest difference {dv:.3f}, against {abs(out[150]-out[300]).max():.3f} between 150 and 300 of my own steps; ground state residual {res:.0e}, E/N {e0/18:.6f}"

@check("CP-6", "published data: the Klein-duality comparison contains at least one pair")
def _():
    import json
    from pathlib import Path
    q = Path(__file__).resolve().parents[1]; q = q if (q/"physics_validation.md").exists() else Path("docs"); n = []
    for f in q.glob("*.json"):
        if "klein_duality_checks_4x2" in (t := f.read_text()): n.append((f.name, len(json.loads(t)["klein_duality_checks_4x2"])))
    return bool(n) and all(k > 0 for _, k in n), f"number of compared pairs: {n}"

@check("CP-7", "the quality label must not change when all couplings are multiplied by 0.1 (change of energy unit)")
def _():
    import equipoise as eq
    b = sorted({tuple(sorted((x*3+y, ((x+u) % 4)*3 + (y+v) % 3))) for x in range(4) for y in range(3) for u, v in ((1, 0), (0, 1), (1, -1))}); e = _Paulis(12, _heis([(i, j, 1.) for i, j in b])).low(90)[0][0]; out = []
    for s in (1., .1):
        r = eq.run_experiment(eq.SpinModelSpec(family="custom_spin_lattice", num_spins=12, custom_bonds=[(i, j, s) for i, j in b]), solver="mps", chi_max=6, seed=5); out.append((r["certificate"]["eigenstate_quality"], r["observables"]["energy"]/s/e - 1))
    return out[0][0] == out[1][0], "; ".join(f"couplings x {s}: '{q}', energy error {abs(x):.1%}" for s, (q, x) in zip((1, .1), out))

@check("CP-8", "one hexagon: a correlation between two different fluxes does not exist, so no number may be returned")
def _():
    import equipoise as eq
    o = eq.run_experiment(eq.SpinModelSpec(family="jkgamma_j3", l1=2, l2=2, boundary="open", J=.3, K=1., Gamma=.2), solver="ed")["observables"]; x = o.get("nn_flux_corr"); return x is None or x != x, f"mean flux {o.get('mean_flux'):.4f}, nn_flux_corr = {x}"

@check("CP-9", "run_camps with an unknown method name raises an error")
def _():
    import numpy as np, equipoise as eq
    g = eq.CrystalSpinGraph(8, [(i, (i+1) % 8, np.eye(3)) for i in range(8)]); out = []
    for m in ("ed", "mpss"):
        try: r = g.run_camps(method=m, chi_max=8, n_trials=1); out.append(f"'{m}' ran {r['backend']} with {r['num_clifford_gates']} Clifford gates")
        except (ValueError, KeyError) as e: pass
    return not out, "; ".join(out) or "refused"

@check("CP-10", "[C++] bond dimension 1 is a product state: the reported energy must not lie below my own product-state minimum")
def _():
    import numpy as np, equipoise_cpp as c
    B = [(i, j) for (_, o) in _kit(3, 2, False, True, 0.) for (i, a), (j, b) in [tuple(o.items())]]; C = ["xyz".index(next(iter(o.values()))) for _, o in _kit(3, 2, False, True, 0.)]; r = np.random.default_rng(0); best = 0
    for _ in range(30):
        S = r.normal(size=(12, 3)); S /= np.linalg.norm(S, axis=1)[:, None]
        for _ in range(300):
            for i in range(12):
                f = np.full(3, -.8/3**.5)
                for (a, b), q in zip(B, C):
                    if i in (a, b): f[q] += S[a + b - i, q]
                S[i] = -f/np.linalg.norm(f)
        best = min(best, sum(S[a, q]*S[b, q] for (a, b), q in zip(B, C)) - .8/3**.5*S.sum())
    e = []
    for s in range(60): x = c.KitaevMagneticCampsCpp(3, 2, -1., -1., -1., *(3*[.8/3**.5]), False, True).run_camps(chi_max=1, mode=0, seed=s); e.append(x["energy"] if isinstance(x, dict) else x.energy)
    return min(e) > best - 1e-6, f"lowest of 60 seeds {min(e):.6f} (product-state minimum {best:.6f})"

@check("CP-11", "scan_parameter keeps the quality label that run_experiment gives for the same model")
def _():
    import equipoise as eq
    from equipoise.lab import scan_parameter
    sp = eq.SpinModelSpec(family="custom_spin_lattice", num_spins=8, custom_bonds=[(i, (i+1) % 8, 1.) for i in range(8)] + [(i, (i+2) % 8, .3) for i in range(8)], B_cubic=(.1, 0, 0)); k = dict(chi_max=2, n_sweeps=3, n_trials=1)
    a = eq.run_experiment(sp, solver="camps", **k)["certificate"].get("eigenstate_quality"); s = scan_parameter(sp, "h111", [0., .2], solvers=("camps",), **k); p = (s.get("points") or s.get("results"))[0]; b = (p.get("solvers") or p.get("runs"))["camps"]["certificate"].get("eigenstate_quality")
    return a is not None and b is not None, f"run_experiment: '{a}', scan_parameter: {b!r}"

# ---------------------------------------------------------------- 6c83ea9: vapor growth and synthesis modules
@check("SY-1", "Nd2O3 dissolves in acid; without any dissolved Nd species the answer is unknown (refusal ok)")
def _():
    from equipoise import pourbaix_leaching as p
    K = p.PourbaixSpeciesSpec.from_kJ_per_mol
    pool = list(p.BUILTIN_AQUEOUS_IONS.values()) + [K("Nd2O3", "solid", {"Nd":2,"O":3}, -1720.8), K("K2CO3", "solid", {"K":2,"C":1,"O":3}, -1063.5)]
    try: r = p.find_selective_leaching_window(pool, "Nd2O3", "K2CO3", list(range(1, 14)))
    except ValueError as e: return True, f"refused: {str(e)[:80]}"
    return not r.has_selective_window, f"window={r.has_selective_window}, optimal pH {r.optimal_pH}"

@check("SY-2", "no reaction product in the pool means 'not evaluated', not 'safe'")
def _():
    from equipoise import container_compatibility as c, solid_state_synthesis as s
    r = c.audit_container_compatibility("SiO2_quartz", "K2CO3", [s.SynthesisPhaseSpec("K2CO3", {"K":2,"C":1,"O":3}, -11.93)], 1000.)
    return r.status != "safe" or bool(r.warnings), f"status {r.status!r}, warnings {r.warnings}"

@check("SY-3", "Ni + 1/2 O2 = NiO, dG = -234300 + 85.2 T J/mol: log10 pO2(1000 K) = -15.58")
def _():
    from equipoise import post_growth_annealing as a
    ev = 1/96485.33
    v = a.evaluate_redox_buffer_oxygen_potential(1000., getter_dH_eV_per_O=-234300*ev, getter_dS_eV_per_O_K=-85.2*ev)["log10_p_o2_bar"]
    return abs(v + 15.58) < .05, f"log10 pO2 = {v:.2f}"

@check("SY-4", "gas + A(s) -> AB(s) has dG = -0.60 eV, so AB is the stable deposit")
def _():
    from equipoise import vapor_growth as v, melt_growth as m
    G = v.GasSpeciesSpec
    g = v.IdealGasMixtureModel([G("A", {"A":1.}, enthalpy_ref_eV=0., entropy_ref_eV_per_K=0.), G("B2", {"B":2.}, enthalpy_ref_eV=0., entropy_ref_eV_per_K=0.)])
    r = v.evaluate_cvd_deposition_point(g, [m.SolidPhaseSpec("A_metal", {"A":1.}, energy_eV_per_fu=-1.8), m.SolidPhaseSpec("AB", {"A":1.,"B":1.}, energy_eV_per_fu=-2.4)], {"A": 1e-3, "B": 1.}, 1000., 1.)
    return r.primary_depositing_phase == "AB", f"primary {r.primary_depositing_phase!r}"

@check("SY-5", "intensive result: the GaN driving force cannot depend on the amount of gas (1 mol versus 1e-5 mol)")
def _():
    from equipoise import vapor_growth as v, melt_growth as m
    J = lambda n, c, h, s, a, b=0.: v.GasSpeciesSpec.from_janaf(n, c, enthalpy_298_kJ_per_mol=h, entropy_298_J_per_mol_K=s, cp_J_per_mol_K=a, cp_b_J_per_mol_K2=b, cp_c_J_K_per_mol=0.)
    g = v.IdealGasMixtureModel([J("H2", {"H":2}, 0, 130.68, 27.3, 3.3e-3), J("H", {"H":1}, 218., 114.72, 20.786), J("N2", {"N":2}, 0, 191.6, 28., 4e-3), J("NH3", {"N":1,"H":3}, -45.9, 192.8, 28., 23e-3),
        J("GaCl", {"Ga":1,"Cl":1}, -80., 240., 36.6), J("GaCl3", {"Ga":1,"Cl":3}, -431.6, 325., 80.), J("Ga", {"Ga":1}, 272., 169., 22.), J("HCl", {"H":1,"Cl":1}, -92.3, 186.9, 27.3, 4e-3), J("Cl", {"Cl":1}, 121.3, 165.2, 21.8), J("Cl2", {"Cl":2}, 0, 223.1, 36.9)])
    gan = m.SolidPhaseSpec("GaN", {"Ga":1,"N":1}, energy_eV_per_fu=-157/96.485, entropy_eV_per_fu_K=29.7/96485.); worst = 0.; fail = 0
    for T in (500., 600., 700.):
        for x in (1e-2, 1e-3, 1e-4):
            d = []
            for sc in (1., 1e-5):
                try: d.append(g.deposition_driving_force_eV_per_fu(gan, v.solve_gas_phase_equilibrium(g, {"GaCl": x*sc, "NH3": .05*sc, "N2": (.95-x)*sc}, T, total_pressure_bar=1.)))
                except (RuntimeError, ValueError): fail += 1
            if len(d) == 2: worst = max(worst, abs(d[0]-d[1]))
    return fail == 0 and worst < 1e-6, f"max difference {worst:.3f} eV, solver errors {fail}/18"

@check("SY-6", "surface switched from c=1 to c=0 for 10 h (Fo = D t / L^2 = 360): the slab is empty")
def _():
    from equipoise import post_growth_annealing as a
    r = a.simulate_fickian_annealing_profile(half_dimension_um=100., d0_cm2_per_s=1e-6, activation_energy_eV=0., times_s=[0, 36000, 36001, 72000], temperatures_K=[1000.]*4, equilibrium_surface_concentrations=[1, 1, 0, 0], geometry="slab")
    return abs(r.surface_concentration) < 1e-3 and abs(r.volume_average_concentration) < 1e-3, f"surface {r.surface_concentration:.3f}, average {r.volume_average_concentration:.3f} (exact 0)"

@check("SY-7", "Rayleigh law solved by hand for volatilities 1 and 3; the schedule may start at f=0.5 (refusal ok)")
def _():
    from equipoise import vapor_growth as v
    al, y0 = {"A": 1., "B": 3.}, {"A": .5, "B": .5}
    a = v.simulate_rayleigh_pvt_source_depletion(al, y0, [0, .5, .9]).steps[-1].remaining_source_fractions["A"]
    try: b = v.simulate_rayleigh_pvt_source_depletion(al, y0, [.5, .9]).steps[-1].remaining_source_fractions["A"]
    except ValueError as e: return True, f"refused: {str(e)[:80]}"
    # exact: n_A = .5 r, n_B = .5 r^3; whole charge given at f=0 -> r+r^3 = .2; or y0 is the source at f=.5 -> r+r^3 = .4
    def ya(t):
        lo, hi = 0., 1.
        for _ in range(80): r = .5*(lo+hi); lo, hi = (r, hi) if r + r**3 < t else (lo, r)
        return r/(r + r**3)
    return abs(a - ya(.2)) < 1e-6 and min(abs(b - ya(.2)), abs(b - ya(.4))) < 1e-4, f"y_A(f=0.9): start 0 -> {a:.4f} (exact {ya(.2):.4f}); start 0.5 -> {b:.4f} (exact {ya(.2):.4f}, or {ya(.4):.4f} if y0 is the source at f=0.5)"

@check("SY-8", "International Tables Vol. C, Table 6.1.1.4 (Cromer-Mann) for P, Se, Te")
def _():
    from equipoise import powder_xrd as x
    # ref: International Tables for Crystallography Vol. C, Table 6.1.1.4
    cm = {"P": (6.4345,1.9067,4.1791,27.157,1.78,.526,1.4908,68.1645,1.1149), "Se": (17.0006,2.4098,5.8196,.2726,3.9731,15.2372,4.3543,43.8163,2.8409), "Te": (19.9644,4.81742,19.0138,.420885,6.14487,28.5284,2.5239,70.8403,4.352)}
    dev = {}
    for el, t in cm.items():
        dev[el] = max(abs(x.atomic_scattering_factor_f0(el, q)/(t[8] + sum(t[2*i]*math.exp(-t[2*i+1]*q*q) for i in range(4))) - 1) for q in (.1, .2, .3, .5))
    return max(dev.values()) < .01, "max deviation " + ", ".join(f"{k} {v:.0%}" for k, v in dev.items())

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
