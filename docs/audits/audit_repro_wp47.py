#!/usr/bin/env python3
"""Acceptance checks V26-1 and V26-2 (work package WP47, see AUDIT_HANDOFF_WP47.md), written against main 305cbf1 (fixes of WP46).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp47.py [ID ...]
References: a definition (a parameter that is emptied gives the same model as one that was never given) and an own exact diagonalization.
AUDIT_SEED=<integer> (default 26) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the check with at least three seeds. Do not tune the code or this file to make a check pass.
A clear ValueError is accepted for None ("refusal ok"), never for a number.
"""
import collections, dataclasses, json, os, sys, time, warnings
import numpy as np
warnings.simplefilter("ignore")
SEED = int(os.environ.get("AUDIT_SEED", "26"))
CHECKS = []
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco

def _rng(k): return np.random.default_rng([SEED, 2600+k])

_O = dict(bc_x="open", bc_y="open")
# model: (family, always given, optional parameters with a value that is not the default)
MODELS = {
 "spin-1/2 chain": ("heisenberg_xyz_chain", dict(n_sites=4, J=1.), dict(Jx=.6, Jz=1.3, sz_target=1, two_sz=2, hz=.8, hx=.7, B_cubic=(.1, 0., .7), g_c=2.2, bc_x="periodic")),
 "Shastry-Sutherland": ("shastry_sutherland_2d", dict(l1=1, l2=2, **_O), dict(J=.7, Jz=1.3, J_prime=.4, Jz_prime=.6, J_dimer=.7, Jz_dimer=1.3, J_inter=.4, Jz_inter=.6, sz_target=1, hz=1.4, h111=.9)),
 "triangular": ("triangular_2d", dict(l1=3, l2=2, **_O), dict(J=.7, Jz=1.3, J_prime=.4, Jz_prime=.6, sz_target=1)),
 "spin-1 chain": ("spin1_haldane_chain", dict(n_sites=4), dict(J=.7, D=.3, D_aniso=.3, beta=.2, beta_bq=.2, sz_target=1, two_sz=2, hz=1.3, bc_x="periodic")),
 "Kitaev-Heisenberg": ("kitaev_heisenberg", dict(l1=2, l2=2), dict(J=.4, K=.6, Kx=.5, Kz=1.2, h111=.3, B_cubic=(.1, .2, .3), g_ab=2., bc_x="periodic", boundary="torus")),
 "J-K-Gamma": ("jkgamma_j3", dict(l1=2, l2=2), dict(J=.4, K=.6, Gamma=.3, J3=.2, boundary="torus")),
 "toric code": ("toric_code_2d", dict(l1=2, l2=2), dict(Je=.6, Jm=.7, hx_toric=.2, hz_toric=.3)),
 "Hubbard chain": ("hubbard_1d", dict(n_sites=4), dict(t=.8, U=3., V=.5, t_prime=.2, n_elec=2, sz_target=1, two_sz=2, mu=.3, bc_x="periodic")),
 "Bose-Hubbard": ("bose_hubbard_1d", dict(n_sites=4), dict(t=.8, U=3., n_bosons=3, n_max=2, mu=.3)),
 "Anderson impurity": ("anderson_impurity_1d", dict(n_sites=4), dict(t=.8, U=3., V_hyb=.7, eps_f=-1., U_bath=.4, n_elec=2, two_sz=2, sz_target=1)),
 "Kondo lattice": ("kondo_lattice_1d", dict(n_sites=3), dict(t=.8, J_K=1.2, J_H=.3, U_c=.7, n_elec=1)),
 "bilayer Hubbard": ("multilayer_hubbard_2d", dict(l1=2, l2=1, n_layers=2, **_O), dict(t=.8, t_perp=.3, U=3., J_perp=.4, V_perp=.2, V_intra=.3, delta_eps_inner=.2, n_elec=2, two_sz=2)),
 "t-J ladder": ("tj_lattice", dict(l1=3, l2=2, bc_y="open", n_holes=2), dict(J=.7, U=8., t=.8, t_perp=.3, J_perp=.4, V_perp=.2, V_intra=.2, include_three_site=True)),
}
# names of one thing (two of them are never given together)
GROUP = {"J_dimer": "J", "Jz_dimer": "Jz", "J_inter": "J_prime", "Jz_inter": "Jz_prime", "D": "D_aniso", "beta": "beta_bq", "hx": "field", "hz": "field", "B_cubic": "field", "h111": "field", "sz_target": "sz", "two_sz": "sz", "bc_x": "bc", "boundary": "bc"}

@check("V26-1", "definition: a parameter that is set to None by dataclasses.replace or with_param, and an entry of a saved t-J model that is emptied, give the energy (exact diagonalization) of a model that was never given it, or a clear refusal; control: setting a number gives the energy of the model built with it")
def _():
    import equipoise as eq
    S = eq.SpinModelSpec; rng = _rng(1); memo = {}
    def E(m): return float(eq.run_experiment(m, solver="ed", compute_gap=False)["observables"]["energy"])
    def built(name, extra):
        key = (name, json.dumps(extra, sort_keys=True))
        if key not in memo:
            fam, base, _o = MODELS[name]
            try: memo[key] = E(S(family=fam, **{**base, **extra}))
            except ValueError: memo[key] = None          # not a valid model
        return memo[key]
    n = ctrl = ctrl_bad = same = refused = 0; bad = []
    for name, (fam, base, opt) in MODELS.items():
        for k in opt:
            for route in ("replace", "with_param")+(("saved",) if fam == "tj_lattice" and k in ("U", "t_perp", "J_perp", "V_perp") else ()):
                for _try in range(20):                    # other parameters, such that both models exist and differ
                    oth, seen = {}, {GROUP.get(k, k)}
                    for q in opt:
                        if GROUP.get(q, q) not in seen and rng.random() < .25: seen.add(GROUP.get(q, q)); oth[q] = opt[q]
                    e0, e1 = built(name, oth), built(name, {**oth, k: opt[k]})
                    if e0 is not None and e1 is not None and abs(e0-e1) > 1e-6: break
                else: continue
                how = str(rng.choice(["built", "loaded", "replace", "with_param"])); start = S(family=fam, **{**base, **oth})
                if how == "with_param" and not isinstance(opt[k], (int, float)): how = "built"
                if how == "replace": m = dataclasses.replace(start, **{k: opt[k]})
                elif how == "with_param":
                    try: m = start.with_param(k, opt[k])
                    except ValueError: how = "built"          # e.g. K next to Kx: refused by design
                if how in ("built", "loaded"): m = S(family=fam, **{**base, **oth, k: opt[k]})
                if how == "loaded": m = S.from_dict(json.loads(json.dumps(m.to_dict())))
                if route == "replace" and getattr(m, k) is None:     # the value is stored under the other name: replace cannot see an edit
                    how = "built"; m = S(family=fam, **{**base, **oth, k: opt[k]})
                ctrl += 1; ctrl_bad += abs(E(m)-e1) > 1e-7; n += 1
                try:
                    if route == "replace": m = dataclasses.replace(m, **{k: None})
                    elif route == "with_param": m = m.with_param(k, None)
                    else: m = S.from_dict({**json.loads(json.dumps(m.to_dict())), k: None})
                    e = E(m)
                except ValueError: refused += 1; continue
                if abs(e-e0) > 1e-7: same += abs(e-e1) < 1e-7; bad.append((f"{name}: {route} {k}=None", how, e1, e0, e))
    ex = "; ".join(f"{a} ({h}): energy {x:.3f}, never given {y:.3f}, returned {z:.3f}" for a, h, x, y, z in bad[:3]); names = collections.Counter(a.split()[-1].split("=")[0] for a, *_r in bad)
    return not bad and not ctrl_bad, f"a number (control): {ctrl_bad} of {ctrl} wrong; None: {len(bad)} of {n} wrong without a word ({same} keep the old value, {len(bad)-same} are a third model), {refused} refused" + (f"; parameters {dict(names)}; e.g. {ex}" if bad else "")

def _sector(L, bonds, D, h, spin, m):
    """lowest level with total S^z = m (None: of all) of sum J (S.S), + D sum Sz^2 - h sum Sz; own matrices"""
    d = int(2*spin)+1; mz = spin-np.arange(d); up = np.zeros((d, d))
    for i in range(1, d): up[i-1, i] = np.sqrt(spin*(spin+1)-mz[i]*(mz[i]+1))
    Z = np.array(np.meshgrid(*[mz]*L, indexing="ij")).reshape(L, -1); n = d**L; H = np.zeros((n, n)); P = np.kron(up, up.T)
    for a, b, J in bonds:
        T = (.5*J*(P+P.T)).reshape(d, d, d, d); I = np.eye(n).reshape([d]*L+[n])
        H += np.moveaxis(np.tensordot(T, I, axes=([2, 3], [a, b])), [0, 1], [a, b]).reshape(n, n)+J*np.diag(Z[a]*Z[b])
    H += np.diag(D*(Z**2).sum(0)-h*Z.sum(0)); q = np.arange(n) if m is None else np.flatnonzero(abs(Z.sum(0)-m) < 1e-9)
    return float(np.linalg.eigvalsh(H[np.ix_(q, q)])[0])

@check("V26-2", "own exact diagonalization in the sector of the total S^z: a spin model with sz_target or two_sz gives the lowest energy of this sector (refusal or a warning ok); controls: the same models without them, and the spin-1 chain with them")
def _():
    import equipoise as eq
    rng = _rng(2); bad = []; n = c = cb = told = 0
    def run(kw):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: e = float(eq.run_experiment(eq.SpinModelSpec(**kw), solver="ed", compute_gap=False)["observables"]["energy"])
            except ValueError: return None, True
        return e, any("sz" in str(x.message).lower() for x in w)
    for _k in range(6):
        J = round(float(rng.uniform(.6, 1.5)), 2); h = round(float(rng.uniform(4.5, 6)), 2)*J; L = 6; ring = [(i, (i+1) % L, J) for i in range(L)]; tree = [(int(rng.integers(0, i)), i, round(float(rng.uniform(.5, 1.5)), 2)) for i in range(1, L)]
        for what, kw, bonds, D, spin in (("spin-1/2 ring", dict(family="heisenberg_xyz_chain", n_sites=L, J=J, bc_x="periodic"), ring, 0., .5), ("own bonds", dict(family="custom_spin_lattice", n_sites=L, custom_bonds=tree), tree, 0., .5),
                                         ("spin-1 chain (control)", dict(family="spin1_haldane_chain", n_sites=4, J=J, D=.3), [(i, i+1, J) for i in range(3)], .3, 1.)):
            size = kw["n_sites"]; m = int(rng.integers(1, 3)); ask = {"sz_target": m} if rng.random() < .5 else {"two_sz": 2*m}
            if spin == .5: c += 1; cb += abs(run(kw)[0]-_sector(size, bonds, D, 0., spin, None)) > 1e-7
            for extra, field, target in ((ask, 0., m),)+((({"sz_target": 0, "hz": h}, h, 0),) if spin == .5 else ()):
                e, t = run({**kw, **extra}); r = _sector(size, bonds, D, field, spin, target)
                if spin == 1.: c += 1; cb += e is None or abs(e-r) > 1e-7; continue
                n += 1; told += t
                if not t and abs(e-r) > 1e-7: bad.append(f"{what}, {', '.join(f'{a} = {b:g}' for a, b in extra.items())}: {e:.4f}, own {r:.4f}")
    return not bad and not cb, f"controls: {cb} of {c} wrong; {len(bad)} of {n} give the energy of another sector without a word, {told} refused or warned" + (f"; e.g. {'; '.join(bad[:2])}" if bad else "")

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
