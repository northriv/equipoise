#!/usr/bin/env python3
"""Acceptance checks for the audit hand-off (base commit 6c83ea9).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro.py [ID ...]
Every check states its reference (hand derivation, conservation law or published table).
At 6c83ea9 every check prints FAIL. After the fix it must print PASS.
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
