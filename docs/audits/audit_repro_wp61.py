#!/usr/bin/env python3
"""Acceptance checks of the series V39 (work package WP61, see AUDIT_HANDOFF_WP61.md), written against main ddb4eec
(verification of f3c939a: sites with occupancy 0 in the CIF reader, warning of the projected-Wannier function).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp61.py [ID ...]
References: own expansion of the symmetry operations in exact fractions, model Hamiltonians whose bands are known, and the
rule that what is left out, changed or missing is refused or named.
AUDIT_SEED=<integer> (default 39) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the check with at least three seeds, with and without the C++ extension.
Do not tune the code or this file to make a check pass.
"""
import os, sys, time, warnings
from collections import Counter
from fractions import Fraction as F
import numpy as np
SEED = int(os.environ.get("AUDIT_SEED", "39"))
CHECKS = []
warnings.simplefilter("ignore")
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco
def _rng(k): return np.random.default_rng([SEED, 3900+k])
COLS = "label occupancy fract_x fract_y fract_z type_symbol"

def _cif(rows, ops=("x,y,z", "-x,-y,-z"), cell=(4., 4., 8., 90, 90, 90), group=None, cols=COLS, extra=""):
    s = "data_test\n"+"".join(f"_cell_{k} {v}\n" for k, v in zip(("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma"), cell))
    if group: s += f"_space_group_name_H-M_alt '{group}'\n"
    if ops: s += "loop_\n_space_group_symop_operation_xyz\n"+"".join(f"'{o}'\n" for o in ops)
    return s+"loop_\n"+"".join(f"_atom_site_{c}\n" for c in cols.split())+"\n".join(rows)+"\n"+extra
def _comp(s): return dict(sorted(Counter(a.element for a in s.sites).items()))
def _lat(cell):
    a, b, c = cell[:3]; al, be, ga = np.radians(cell[3:]); x = np.cos(be); y = (np.cos(al)-np.cos(be)*np.cos(ga))/np.sin(ga)
    return np.array([[a, 0, 0], [b*np.cos(ga), b*np.sin(ga), 0], [c*x, c*y, c*np.sqrt(1-x*x-y*y)]])
def _said(res, *words): return any(all(w in t for w in words) for t in res.get("warnings", []))

ONE = ((1, 0, 0), (0, 1, 0), (0, 0, 1)); INV = tuple(tuple(-x for x in r) for r in ONE); Z3 = ((0, -1, 0), (1, -1, 0), (0, 0, 1)); D2 = ((0, 1, 0), (1, 0, 0), (0, 0, -1)); NUL = (F(0),)*3
GROUPS = {"P -3 m 1": [(Z3, NUL), (D2, NUL), (INV, NUL)], "P 3": [(Z3, NUL)], "R -3 m": [(Z3, NUL), (D2, NUL), (INV, NUL), (ONE, (F(2, 3), F(1, 3), F(1, 3)))]}
def _act(W, t, p): return tuple((sum(W[i][k]*p[k] for k in range(3))+t[i])%1 for i in range(3))
def _group(gens):
    """all operations of the group, in exact fractions"""
    S = {(ONE, NUL)}; front = list(S)
    while front:
        new = {(tuple(tuple(sum(G[i][k]*W[k][j] for k in range(3)) for j in range(3)) for i in range(3)), _act(G, g, t)) for W, t in front for G, g in gens}-S; S |= new; front = list(new)
    return sorted(S)
def _text(W, t): return ",".join("".join(("+" if c > 0 else "-")+v for c, v in zip(r, "xyz") if c)+(f"+{x.numerator}/{x.denominator}" if x else "") for r, x in zip(W, t))
def _hexagonal(rng, nd=4):
    """CIF of a trigonal cell with coordinates rounded to three or four decimals, and the atoms counted in exact fractions"""
    while True:
        name = list(GROUPS)[int(rng.integers(3))]; ops = _group(GROUPS[name]); a, c = round(float(rng.uniform(12, 30) if nd == 4 else rng.uniform(6, 14)), 3), round(float(rng.uniform(16, 40)), 3); x, z = (F(int(rng.integers(700, 4300)), 9973) for _ in range(2)); cell = (a, a, c, 90, 90, 120)
        rows = {"Fe": (F(1, 3), F(2, 3), z), "Cu": (F(2, 3), F(1, 3), F(1, 6)), "O": (x, 2*x, F(1, 2)), "S": (F(0), F(0), z), "Si": (x/2, x/3, z/2)}
        at = {el: sorted({_act(W, t, p) for W, t in ops}) for el, p in rows.items()}; f = np.array([[float(v) for v in q] for l in at.values() for q in l]); d = f[:, None]-f[None]; d -= np.round(d); r = np.linalg.norm(d@_lat(cell), axis=2)+9*np.eye(len(f))
        if r.min() > .8: return name, cell, [f"{el}1 1 "+" ".join(f"{float(v):.{nd}f}" for v in p)+f" {el}" for el, p in rows.items()], [_text(*o) for o in ops], dict(sorted((el, len(l)) for el, l in at.items()))

@check("V39-1", "own expansion in exact fractions; coordinates rounded to three decimals, or to four in cells longer than 12 Angstrom")
def _():
    import equipoise as eq
    rng = _rng(1); bad = []
    for i in range(8):
        nd = 3+i%2; name, cell, rows, ops, want = _hexagonal(rng, nd); got = _comp(eq.parse_cif_structure(_cif(rows, ops, cell, name))["structure"])
        if got != want: bad.append(f"{name}, {nd} decimals, a = {cell[0]}, c = {cell[2]}: {got} instead of {want}")
    return not bad, f"{len(bad)} of 8 cells have a wrong number of atoms" + (f"; {bad[0]}" if bad else "")

@check("V39-2", "rule: a CIF without a list of symmetry operations is refused or named, unless the group has none")
def _():
    import equipoise as eq
    a = round(float(_rng(2).uniform(3.8, 4.1)), 3); rows = ["Sr1 1 0 0 0 Sr", "Ti1 1 0.5 0.5 0.5 Ti", "O1 1 0.5 0.5 0 O"]; out = []; ok = True
    for g, need in (("P m -3 m", True), ("I 4/m m m", True), ("R -3 m", True), ("P 1", False)):
        try: r = eq.parse_cif_structure(_cif(rows, (), (a, a, a, 90, 90, 90), g)); told = any("symmetr" in t.lower() for t in r["warnings"]); out.append(f"{g}: {_comp(r['structure'])}, {'named' if told else 'silent'}")
        except ValueError: told = True; out.append(f"{g}: refused")
        ok &= told == need
    return ok, "; ".join(out)

def _same_place(a, b):
    d = np.array([s.frac_coords for s in a.sites])-np.array([s.frac_coords for s in b.sites]); d -= np.round(d); return float(np.abs(d@np.array(b.lattice_vectors_angstrom)).max())

@check("V39-3", "rule: a displaced structure has the lattice of the structure it was made from, and atoms displaced by the step")
def _():
    import equipoise as eq
    rng = _rng(3); bad = []; step = .02
    for g in ("A 2", "B 2", "C 2/m", "I 4", "F 2 2 2"):
        z = round(float(rng.uniform(.3, .4)), 4); t = _cif([f"La1 1 0 0 {z} La", "O1 1 0.5 0 0.1234 O"], (), (4.1, 4.3, 8.2, 90, 90, 90), g)
        for red in (True, False):
            try: r = eq.generate_wyckoff_jacobian_structures(t, step_angstrom=step, reduce_to_primitive=red)
            except ValueError: continue          # refused, see V39-2
            b = r["base_structure"]; vol = lambda s: abs(np.linalg.det(np.array(s.lattice_vectors_angstrom))); m = [q[k] for q in r["modes"] for k in ("plus_structure", "minus_structure")]; ratio = {float(round(vol(s)/vol(b), 3)) for s in m}; same = ratio == {1.} and all(len(s.sites) == len(b.sites) for s in m)
            if len(m) != 12 or not same or max(_same_place(s, b) for s in m) > 1.01*step: bad.append(f"{g}, reduce_to_primitive={red}: {len(m)} structures (12), volume ratio {sorted(ratio)}")
    return not bad, "; ".join(bad) or "ten cases: same lattice, displaced by the step"

@check("V39-4", "rule: an empty site has no coordinate, and the atoms of a mixed site move together")
def _():
    import equipoise as eq
    rng = _rng(4); x, y, z = (f"{v:.4f}" for v in rng.uniform(.12, .38, 3)); o = "O1 1 0.5 0.5 0.1 O"; run = lambda rows: eq.generate_wyckoff_jacobian_structures(_cif(rows), step_angstrom=.02)
    ref = run([f"La1 1 {x} {y} {z} La", o]); bad = []
    for nm, rows in (("empty site after the atom", [f"La1 1 {x} {y} {z} La", f"Ba1 0 {x} {y} {z} Ba", o]), ("empty site before the atom", [f"Ba1 0.000 {x} {y} {z} Ba", f"La1 1 {x} {y} {z} La", o]), ("mixed site", [f"La1 0.5 {x} {y} {z} La", f"Ba1 0.5 {x} {y} {z} Ba", o]), ("mixed site, listed at the inverted position", [f"La1 0.5 {x} {y} {z} La", f"Ba1 0.5 -{x} -{y} -{z} Ba", o])):
        r = run(rows); same = r["free_coordinates"] == ref["free_coordinates"] and all(_same_place(p["plus_structure"], q["plus_structure"]) < 1e-6 for p, q in zip(r["modes"], ref["modes"]))
        if not same: bad.append(f"{nm}: {r['free_coordinates']}, {sum(_same_place(q['plus_structure'], r['base_structure']) < 1e-6 for q in r['modes'])} of them move no atom")
    return not bad, "; ".join(bad) or f"coordinates {ref['free_coordinates']} in all cases"

@check("V39-5", "moments counted by hand; own expansion in exact fractions")
def _():
    import equipoise as eq
    rng = _rng(5); m1, m2 = np.round(rng.uniform(1, 4, 2), 2).tolist(); mom = "loop_\n_atom_site_moment.label\n_atom_site_moment.crystalaxis_x\n_atom_site_moment.crystalaxis_y\n_atom_site_moment.crystalaxis_z\n"
    r = eq.parse_mcif_magnetic_structure(_cif(["Fe1 0 0.5 0.5 0.5 Fe", "Mn1 1 0.5 0.5 0.5 Mn", "O1 1 0 0 0 O"], extra=mom+f"Mn1 0 0 {m1}\nFe1 0 0 {m2}\n")); net = float(r["net_moment_cart_muB"][2]); ok = abs(net-m1) < 1e-9 and _comp(r["structure"]) == {"Mn": 1, "O": 1}; out = [f"empty Fe site: {_comp(r['structure'])}, net moment {net:.2f} (exact {m1:.2f})"]
    r = eq.parse_mcif_magnetic_structure(_cif(["Mn1 0.5 0.5 0.5 0.5 Mn", "Fe1 0.5 0.5 0.5 0.5 Fe", "O1 1 0 0 0 O"], extra=mom+f"Mn1 0 0 {m1}\nFe1 0 0 {m2}\n")); told = _said(r, "Mn1", "Fe1"); ok &= told; out.append(f"mixed site: {_comp(r['structure'])}, {'named' if told else 'silent'}")
    name, cell, rows, ops, want = _hexagonal(rng); got = _comp(eq.parse_mcif_magnetic_structure(_cif(rows, ops, cell, name))["structure"]); ok &= got == want; out.append(f"{name}, a = {cell[0]}: {got}" + ("" if got == want else f" instead of {want}"))
    return ok, "; ".join(out)

@check("V39-6", "rule: two atoms that are closer than any bond are never returned without a word")
def _():
    import equipoise as eq
    rng = _rng(6); bad = []; out = []
    for d in np.round(np.r_[rng.uniform(.005, .09, 3), rng.uniform(.15, .3, 1), 1.2], 3):
        r = eq.parse_cif_structure(_cif(["La1 0.5 0 0 0.3 La", f"Sr1 0.5 0 0 {.3+d/8:.6f} Sr", "O1 1 0.5 0.5 0.1 O"])); told = any("La1" in t and "Sr1" in t for t in r["warnings"]); out.append(f"{d} A: {_comp(r['structure'])}, {'named' if told else 'silent'}")
        if told != (d < .5) or (d > .5 and _comp(r["structure"]) != {"La": 2, "O": 2, "Sr": 2}): bad.append(d)
    return not bad, "; ".join(out)

@check("V39-7", "rule: what the CIF reader left out reaches the functions that take a CIF")
def _():
    from equipoise import substitutional_lattice as sl
    x = round(float(_rng(7).uniform(.05, .3)), 2); t = _cif([f"Li1 {x} 0 0 0 Li", f"Ni1 {1-x:.2f} 0 0 0 Ni", "O1 1 0.5 0.5 0.25 O"]); out = {}
    for nm, f in (("resolve_crystal_structure", lambda c: sl.resolve_crystal_structure(c)), ("enumerate_neighbor_shells", lambda c: sl.enumerate_neighbor_shells(c, "O", anion_element=None))):
        said = []
        for c in (t, _cif(["Ni1 1 0 0 0 Ni", "O1 1 0.5 0.5 0.25 O"])):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try: f(c); told = any("Li1" in str(q.message) and "Ni1" in str(q.message) for q in w)
                except ValueError as e: told = "Li1" in str(e)
            said.append(told)
        out[nm] = said
    return all(v == [True, False] for v in out.values()), "; ".join(f"{k}: mixed site {'named' if v[0] else 'silent'}, ordered cell {'warns' if v[1] else 'quiet'}" for k, v in out.items())

def _projections(Hs, no, ks=None):
    """atomic_proj.xml of model Hamiltonians whose first `no` basis states are the target orbitals"""
    from equipoise.abinitio import RYDBERG_TO_EV as Ry
    L = [f'<PROJECTIONS><HEADER NUMBER_OF_BANDS="{len(Hs[0])}" NUMBER_OF_K-POINTS="{len(Hs)}" NUMBER_OF_SPIN_COMPONENTS="1" NUMBER_OF_ATOMIC_WFC="{no}" FERMI_ENERGY="0.0"/><EIGENSTATES>']
    for i, H in enumerate(Hs):
        e, v = np.linalg.eigh(H); L.append("<E>"+" ".join(f"{q/Ry:.15f}" for q in e)+"</E><PROJS>"+"".join(f'<ATOMIC_WFC index="{o+1}" spin="1">'+" ".join(f"{q:.15f} 0.0" for q in v[o])+"</ATOMIC_WFC>" for o in range(no))+"</PROJS>")
    return "\n".join(L)+"</EIGENSTATES></PROJECTIONS>"
def _wannier(t, no, n, **k):
    import equipoise as eq
    return eq.parse_qe_atomic_proj_wannier(t, state_indices=list(range(1, no+1)), kgrid=n, energy_unit="eV", **k)
WIDEN, NARROW = ("widen", "wider", "extend", "enlarge", "raise the upper"), ("narrow", "raise the lower")

@check("V39-8", "models with known bands: the advice of the warning removes the problem")
def _():
    rng = _rng(8); e0 = round(float(rng.uniform(3.6, 4.2)), 2); v = round(float(rng.uniform(.3, .6)), 2); out = []; ok = True
    H = [np.array([[e0+1.5*np.cos(2*np.pi*i/8), v, 0], [v, -3., .2], [0, .2, -6.]]) for i in range(8)]; t = _projections(H, 1); r = _wannier(t, 1, (8, 1, 1), energy_window_eV=(-7, 4.5)); w = " ".join(r["warnings"]).lower()
    fixed = {k: _wannier(t, 1, (8, 1, 1), energy_window_eV=e)["warnings"] == [] for k, e in (("wider", (-7, 7)), ("narrower", (-3.5, 4.5)))}; good = bool(w) and any(k in w for k in WIDEN) and not any(k in w for k in NARROW); ok &= good and fixed == {"wider": True, "narrower": False}; out.append(f"band above the window (a wider window helps: {fixed['wider']}, a narrower one: {fixed['narrower']}): advice {'right' if good else 'wrong'}")
    r = _wannier(_projections([np.diag([4.0, -3.])]*4, 1), 1, (4, 1, 1), energy_window_eV=(-4, 3.9), band_selection="smooth_window", window_smearing_eV=(.1, .1)); w = " ".join(r["warnings"]).lower(); good = bool(w) and any(k in w for k in WIDEN) and "smooth_window'" not in w; ok &= good; out.append(f"smooth_window, band at the edge: advice {'right' if good else 'wrong'}")
    def h(c): m = np.diag([-1., -1., -1.+.05*c, -1.6, -.4]); m[0, 2] = 1.4; m[1, 3] = m[1, 4] = .4+.15*c; m[0, 1] = .03; return np.triu(m)+np.triu(m, 1).T
    t = _projections([h(c) for c in (1, 0, -1, 0)], 2); w = " ".join(_wannier(t, 2, (4, 1, 1), energy_window_eV=(-3.5, 4.5))["warnings"]).lower(); fixed = _wannier(t, 2, (4, 1, 1), energy_window_eV=(-1.3, 4.5))["warnings"] == []; good = fixed and any(k in w for k in NARROW) and not any(k in w for k in WIDEN); ok &= good; out.append(f"ligand band taken: advice {'right' if good else 'wrong'}")
    return ok, "; ".join(out)

@check("V39-9", "CIF dictionary (the default occupancy is 1) and rules for small cases")
def _():
    import equipoise as eq
    x = f"{float(_rng(9).uniform(.3, .7)):.2f}"; bad = []
    for tok in (".", "?"):
        try: ok = _comp(eq.parse_cif_structure(_cif([f"La1 {tok} 0 0 0 La"]))["structure"]) == {"La": 1}
        except ValueError as e: ok = "occupancy" in str(e).lower()
        if not ok: bad.append(f"occupancy '{tok}': error without a reason")
    try: n = len(eq.parse_cif_structure(_cif(["La1 0 0 0 0 La"]))["structure"].sites); bad.append(f"only empty sites: a structure with {n} atoms")
    except ValueError: pass
    r = eq.parse_cif_structure(_cif([f"Fe1 {x} 0 0 0 Fe2+", f"Fe2 {1-float(x):.2f} 0 0 0 Fe3+", "O1 1 0.5 0.5 0.25 O"]))
    if _comp(r["structure"]) != {"Fe": 1, "O": 2} or _said(r, "composition", "not that of the CIF"): bad.append("Fe2+ and Fe3+ on one site: the right composition is called wrong")
    try: ok = len(eq.generate_wyckoff_jacobian_structures(_cif(["La1 1 0 0 0.36 La 'heavy atom'", "O1 1 0.5 0.5 0.1 O ''"], cols=COLS+" details"))["modes"]) == 6
    except ValueError: ok = False
    if not ok: bad.append("a column with quoted text breaks the displaced structures")
    return not bad, "; ".join(bad) or "all as expected"

@check("V39-10", "rules: a threshold outside [0, 1] is refused; k points that are not used are not judged")
def _():
    v = round(float(_rng(10).uniform(.2, .4)), 3); bad = []; ks = [(i/3, j/3, l/4) for i in range(3) for j in range(3) for l in range(4)]; t = _projections([np.array([[-1.+3*(1-np.cos(2*np.pi*k[2])), v], [v, -3.]]) for k in ks], 1)
    for x in (float("nan"), -1., 5.):
        try: _wannier(t, 1, (3, 3, 4), kpoints_crystal=ks, energy_window_eV=(-9, 9), weak_projection_singular_value=x); bad.append(f"threshold {x} is accepted")
        except ValueError: pass
    r = _wannier(t, 1, (3, 3, 4), kpoints_crystal=ks, energy_window_eV=(-4, 3), project_2d_kz_average=True); z = sorted({ks[i][2] for i in r["weak_projection_k_indices"]}); bad += [f"kz0_slice uses kz = 0 only, warning for kz = {z}"]*bool(z)
    full = _wannier(t, 1, (3, 3, 4), kpoints_crystal=ks, energy_window_eV=(-4, 3)); bad += ["no warning for the full grid"]*(sorted({ks[i][2] for i in full["weak_projection_k_indices"]}) != [.5])
    return not bad, "; ".join(bad) or "refused; only k points in use are judged"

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
