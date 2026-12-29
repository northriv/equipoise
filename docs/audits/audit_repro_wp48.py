#!/usr/bin/env python3
"""Acceptance checks V27-1 to V27-9 (work package WP48, see AUDIT_HANDOFF_WP48.md), written against main ff97663 (spin ice: O(N) kernel, demagnetization, local fields, CLI).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp48.py [ID ...]
References: own Ewald sums and direct Fourier sums (written from the definitions, no equipoise code), own averages over the recorded configurations, published couplings.
AUDIT_SEED=<integer> (default 27) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the check with at least three seeds, with the C++ extension and without. Do not tune the code or this file to make a check pass.
"""
import contextlib, io, itertools, json, math, os, pathlib, re, sys, tempfile, time, tracemalloc, warnings
import numpy as np
warnings.simplefilter("ignore")
SEED = int(os.environ.get("AUDIT_SEED", "27"))
CHECKS = []
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco

def _rng(k): return np.random.default_rng([SEED, 2700+k])

# ---- own lattice and Ewald sum; lengths in cubic cells, moments are unit vectors -----------------------------------------------
FCC = np.array([[0, 0, 0], [0, 2, 2], [2, 0, 2], [2, 2, 0]]); TET = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]])
AXES = -np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])/math.sqrt(3)
RNN3 = (math.sqrt(2)/4)**3                     # nearest-neighbour distance cubed
KB = 0.6717138155                              # mu_B / k_B in K/T
MU = 0.92740100783                             # mu_0 mu_B / (4 pi A^3) in T

def _lattice(box):
    r = np.array([4*np.array(c)+f+t for c in itertools.product(*map(range, box)) for f in FCC for t in TET])
    return r, np.tile(AXES, (len(r)//4, 1))

def _tensor(dr, box, same):
    """T(dr) of the energy p.T.q of two dipoles with all periodic images, no field at G = 0; same: a dipole with its own images"""
    L = np.array(box, float); al = 2.2/L.min(); vol = L.prod()
    n = np.array(list(itertools.product(*[range(-k, k+1) for k in np.ceil(6.2/al/L).astype(int)+1])))*L; R = dr+n; r = np.linalg.norm(R, axis=1)
    ok = (al*r < 6.2) & ((r > 1e-9) | (not same)); R, r = R[ok], r[ok]
    e = np.array([math.erfc(al*x) for x in r]); g = 2*al/math.sqrt(math.pi)*np.exp(-(al*r)**2)
    d1, d2 = -(e/r**2+g/r), 2*e/r**3+2*g/r**2+2*al**2*g
    T = -np.einsum("k,ka,kb->ab", (d2-d1/r)/r**2, R, R)-np.sum(d1/r)*np.eye(3)
    G = np.array(list(itertools.product(*[range(-k, k+1) for k in np.ceil(12.4*al*L/2/math.pi).astype(int)+1])))*2*math.pi/L; g2 = (G**2).sum(1); ok = (g2 > 1e-12) & (g2 < (12.4*al)**2); G, g2 = G[ok], g2[ok]
    T += np.einsum("k,ka,kb->ab", 4*math.pi/vol*np.exp(-g2/4/al**2)/g2*np.cos(G@dr), G, G)
    return T-(4*al**3/(3*math.sqrt(math.pi))*np.eye(3) if same else 0)

def _pairs(box):
    """T for all pairs of spins, by their distance"""
    r, _d = _lattice(box); b = 4*np.array(box); tab = {}
    key = [[tuple((r[i]-r[j]) % b) for j in range(len(r))] for i in range(len(r))]
    for row in key[:4]+key[4:]:
        for k in row:
            if k not in tab: tab[k] = _tensor(np.array(k)/4., box, k == (0, 0, 0))
    return np.array([[tab[k] for k in row] for row in key])

def _own_s(conf, r, d, Q):
    """S_perp(Q) per spin, averaged over the configurations"""
    F = (conf*np.exp(-1j*(r@Q)))@d; q2 = Q@Q
    return float(np.mean(np.sum(abs(F)**2, 1)-(abs(F@Q)**2/q2 if q2 > 0 else 0.)))/len(r)

def _backends():
    from equipoise.spin_ice import _cpp
    return (True, False) if _cpp is not None and os.environ.get("EQUIPOISE_PURE_PYTHON", "0") != "1" else (False,)

def _cli(*argv):
    from equipoise import cli
    out, err = io.StringIO(), io.StringIO(); old = sys.argv; code = 0
    try:
        sys.argv = ["equipoise", *map(str, argv)]
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try: code = cli.main() or 0
            except SystemExit as e: code = e.code or 0
            except Exception as e: code = f"{type(e).__name__}: {e}"
    finally: sys.argv = old
    return code, out.getvalue()

@check("V27-1", "own list of all 2^16 energies: configurations with a total Boltzmann probability below 1e-10 must not occur in a run; control: the same run without the low-temperature (BKL) updates")
def _():
    from equipoise.spin_ice import PyrochloreSpinIceModel as M
    rng = _rng(9); bad = []; n = 0; ctrl = 0; box = (1, 1, 1); r, d = _lattice(box); T0 = _pairs(box); off = 1-np.eye(16)
    near = sum(np.all((r[:, None]+np.array(v)-r[None]) % 4 == 0, axis=2).astype(float) for v in itertools.product((-1, 0, 1), repeat=3) if sum(x*x for x in v) == 2)
    S = 1.-2.*((np.arange(1 << 16)[:, None] >> np.arange(16)) & 1)
    for k in range(4):
        J, D, mu = float(rng.uniform(-4, -2)), float(rng.uniform(1, 1.6)), 10.; B = np.zeros(3) if k == 0 else rng.normal(size=3); B = B if k == 0 else B/np.linalg.norm(B)*float(rng.uniform(1, 6))
        K = off*(D*RNN3*np.einsum("ia,ijab,jb->ij", d, T0, d)-J*near*(d@d.T)); h = mu*KB*(d@B); E = .5*np.einsum("mi,mi->m", S@K, S)-S@h; E -= E.min()
        g = np.flatnonzero(E < 1e-6); flip = min(E[i ^ (1 << b)] for i in g for b in range(16)); T = [flip/x for x in (5., 15., 60., 150.)]   # flip: smallest cost of one flip from a ground state
        m = M(lx=1, J_global_K=J, D_dipolar_K=D, mu_eff_muB=mu, field_tesla=B)
        for cpp in _backends():
            for bkl in (True, False):
                nm = 300 if cpp else 60; q = m.run_cmc(T, n_therm=100, n_meas=nm, snapshot_stride=1, max_snapshots_per_T=nm, seed=int(rng.integers(1 << 30)), use_cpp=cpp, enable_bkl_low_t=bkl)
                for t, conf in zip(T, q["sampled_sigmas_per_T"]):
                    w = np.exp(-E/t); w /= w.sum(); o = np.argsort(-E, kind="stable"); rare = np.zeros(1 << 16, bool); rare[o[np.cumsum(w[o]) < 1e-10]] = True
                    x = int(rare[((np.array(conf) < 0).astype(np.int64) << np.arange(16)).sum(1)].sum()); n += bkl; ctrl += 0 if bkl else x
                    if bkl and x: bad.append(f"|B| = {np.linalg.norm(B):.1f} T, T = {t:.2f} K, {'C++' if cpp else 'Python'}: {x} of {nm} configurations")
    return not bad and ctrl == 0, f"control: {ctrl} such configurations; {len(bad)} of {n} temperatures wrong" + ("" if len(_backends()) == 2 else " (no C++ extension: only Python was checked)") + (f"; e.g. {'; '.join(bad[:3])}" if bad else "")

@check("V27-2", "own Fourier sums over every measured configuration; own mean of |B| over the recorded configurations; a correlation matrix is not a list of configurations")
def _():
    from equipoise.spin_ice import PyrochloreSpinIceModel as M
    rng = _rng(1); bad = []; n = 0; ctrl = 0.; worst = 0.
    for box in ((1, 1, 1), (2, 1, 1), (2, 2, 2)):
        r, d = _lattice(box); m = M(lx=box[0], ly=box[1], lz=box[2], J_global_K=float(rng.uniform(-4, -3))); nm = int(rng.integers(30, 60)); s = int(rng.integers(1 << 30))
        kw = dict(n_therm=20, n_meas=nm, seed=s); T = [6., 2.5]
        plain = m.run_cmc(T, **kw); rec = m.run_cmc(T, snapshot_stride=1, max_snapshots_per_T=nm, **kw); conf = np.array(rec["sampled_sigmas_per_T"][-1], float)
        assert np.allclose(conf.T@conf/nm, plain["spin_corr_low_T"])           # the same run
        def compare(f):
            h, k, l = (np.array(f[x]) for x in ("h_rlu", "k_rlu", "l_rlu")); a, b = [], []
            for _k in range(25):
                i, j, q = (int(rng.integers(len(x))) for x in (h, k, l)); a.append(f["s_perp_3d"][i, j, q]); b.append(_own_s(conf, r/4., d, 2*math.pi*np.array([h[i], k[j], l[q]])))
            return float(np.abs(np.array(a)-b).max()/np.mean(b)), float(np.mean(a)), float(np.mean(b))
        ctrl = max(ctrl, compare(m.compute_3d_fft_structure_factor(conf, q_zones=1))[0])
        for what, x in (("result of run_cmc", plain), ("its correlation matrix", plain["spin_corr_low_T"])):
            n += 1
            try: e, a, b = compare(m.compute_3d_fft_structure_factor(x, q_zones=1))
            except ValueError:
                if x is plain: bad.append(f"{what}: refused")
                continue
            worst = max(worst, e)
            if e > 1e-9: bad.append(f"S_perp, {what}, {box}: mean {a:.3f}, own {b:.3f}")
        own = float(np.mean(m.compute_local_fields(conf, site="b_site")["field_magnitudes_T"])); n += 2
        got = m.compute_local_fields(rec, site="b_site")["mean_field_magnitude_T"]
        if abs(got-own) > 1e-9: bad.append(f"|B| at the B site, {nm} recorded configurations, {box}: {got:.4f} T, their mean {own:.4f} T")
        try: got = m.compute_local_fields(plain["spin_corr_low_T"], site="b_site")["mean_field_magnitude_T"]; bad.append(f"|B| of a correlation matrix, {box}: {got:.4f} T instead of a refusal")
        except ValueError: pass
    return not bad and ctrl < 1e-9, f"control (configurations passed directly): {ctrl:.0e}; {len(bad)} of {n} wrong" + (f"; e.g. {'; '.join(bad[:4])}" if bad else "")

@check("V27-3", "definition: one sample has one shape; the 17O fields of a model are those of the demagnetizing factor that its Monte Carlo run uses (explicit argument)")
def _():
    from equipoise.spin_ice import PyrochloreSpinIceModel as M, simulate_spin_ice_17o_nmr as nmr
    rng = _rng(2); bad = []; n = 0; dif = 1.
    pick = lambda q: q["results_per_T"][0]["tet_center_8a_8b"]["mean_B_ice_rule_T"]
    for k in range(3):
        a = float(rng.uniform(.02, .16)); N = [a, a, 1-2*a] if k else [a, 1-2*a, a]; B = [0., 0., round(float(rng.uniform(2, 4)), 2)]; s = int(rng.integers(1000))
        kw = dict(temperatures_K=(1.5,), n_therm=20, n_meas=40, n_snapshots_per_T=12, seed=s, oxygen_site="tet_center"); m = M(lx=1, material_preset="dy2ti2o7", demag_factor=N, field_tesla=B)
        ref = pick(nmr(m, demag_factor=N, **kw)); dif = min(dif, abs(ref-pick(nmr(m, demag_factor=1/3, **kw)))); n += 2
        got = pick(nmr(m, **kw))
        if abs(got-ref) > 1e-9: bad.append(f"N = {np.round(N, 2).tolist()}, B = {B[2]} T: {got:.3f} T, with the shape of the model {ref:.3f} T")
        argv = ["spin-ice", "--lx", 1, "--temperatures", "1.5", "--n-therm", 20, "--n-meas", 40, "--seed", s, "--demag="+",".join(map(repr, N)), "--field="+",".join(map(repr, B)), "--nmr-17o", "--json"]
        code, out = _cli(*argv); j = json.loads(out[out.index("{"):])["nmr_17o"]; kc = {**kw, "oxygen_site": "both", "n_snapshots_per_T": 12}; got = pick(j); ref = pick(nmr(m, demag_factor=N, **kc))
        if abs(got-ref) > 1e-9: bad.append(f"command line, the same: {got:.3f} T, {ref:.3f} T")
    return not bad and dif > 1e-3, f"control: the shape changes the field by at least {dif:.3f} T; {len(bad)} of {n} wrong" + (f"; e.g. {'; '.join(bad[:2])}" if bad else "")

@check("V27-4", "own Ewald sum of the dipolar field of all other ions at an A site (three components), own exchange field along the easy axis")
def _():
    from equipoise.spin_ice import PyrochloreSpinIceModel as M
    rng = _rng(3); bad = []; w = dict(axis=0., across=0.); big = 0.
    for box in ((1, 1, 1), (2, 2, 2)):
        r, d = _lattice(box); T = _pairs(box); vol = float(np.prod(box)); n = len(r); a = 10.12; mu = float(rng.uniform(8, 10.5)); D = KB*MU*mu**2/(a**3*RNN3)
        J = float(rng.uniform(-4, -2)); nm, na = (round(float(x), 3) for x in rng.uniform(0, 1, 2)); m = M(lx=box[0], J_global_K=J, D_dipolar_K=D, mu_eff_muB=mu, lattice_a_angstrom=a, demag_factor=nm)
        s = rng.choice([-1., 1.], (3, n)); off = 1-np.eye(n); tet = np.zeros((n, n))
        b = 4*np.array(box); dv = (r[:, None]-r[None]+b//2) % b-b//2; tet[(dv**2).sum(2) == 2] = 1.   # nearest neighbours (L = 1: each pair twice)
        if box == (1, 1, 1): tet = sum((np.all((r[:, None]+np.array(v)-r[None]) % b == 0, axis=2)).astype(float) for v in itertools.product((-1, 0, 1), repeat=3) if sum(x*x for x in v) == 2)
        for arg, N in ((None, nm), (na, na)):
            Q = T+4*math.pi/vol*N*np.eye(3); f = -mu*MU/a**3*np.einsum("ij,ijab,jb,mj->mia", off, Q, d, s, optimize=True)
            f += (J*(tet*(d@d.T))@s.T).T[:, :, None]*d/(mu*KB)
            got = m.compute_local_fields(s, site="a_site", demag_factor=arg)["fields_T"]; e = got-f; par = np.einsum("mia,ia->mi", e, d); per = np.linalg.norm(e-par[:, :, None]*d, axis=2)
            x, y = abs(par).max(), per.max(); w["axis"] = max(w["axis"], x); w["across"] = max(w["across"], y); big = max(big, abs(f).max())
            if x > 1e-6 or y > 1e-6: bad.append(f"{box}, demag_factor {'of the model' if arg is None else 'argument'}: off by {x:.3f} T along and {y:.3f} T across the axis")
    return not bad, f"largest field {big:.2f} T; {len(bad)} of 4 wrong" + (f"; {'; '.join(bad)}" if bad else "")

@check("V27-5", "T. Yavors'kii et al., Phys. Rev. Lett. 101, 037204 (2008), arXiv:0707.3477: J1 = 3.41 K, J2 = -0.14 K, J3a = J3b = 0.025 K (H = + J S.S; opposite sign in the code); D = 1.3224 K: P. Henelius et al., arXiv:1512.05361")
def _():
    from equipoise.spin_ice import PyrochloreSpinIceModel as M
    m = M(lx=1, material_preset="dy2ti2o7_gdsm"); got = [m.J_global_K, m.J2_global_K, m.J3a_global_K, m.J3b_global_K, m.D_dipolar_K]; ref = [-3.41, .14, -.025, -.025, 1.3224]
    return all(abs(a-b) < 1e-9 for a, b in zip(got, ref)), f"J1, J2, J3a, J3b, D = {got}, published (sign of the code) {ref}"

@check("V27-6", "two runs that are combined have to be independent: correlation of the energies of a run and of its continuation, sweep by sweep; control: a continuation with another seed")
def _():
    from equipoise.spin_ice import PyrochloreSpinIceModel as M
    rng = _rng(5); m = M(lx=1); K = np.array(m.m_total_K); T = [4., 2., 1.]; msg = []; ok = True
    E = lambda q: 0.5*np.einsum("mi,ij,mj->m", q, K, q)
    for cpp in _backends():
        nm = 3000 if cpp else 700; C = {0: [], 1: []}
        for _k in range(5):
            s = int(rng.integers(1 << 30)); kw = dict(n_therm=100, n_meas=nm, snapshot_stride=1, max_snapshots_per_T=nm, use_cpp=cpp); a = m.run_cmc(T, seed=s, **kw)
            for o in (0, 1): b = m.run_cmc(T, seed=s+o, initial_sigmas=a["final_sigmas_all_T"], **kw); C[o].append(np.corrcoef(E(np.array(a["sampled_sigmas_per_T"][-1], float)), E(np.array(b["sampled_sigmas_per_T"][-1], float)))[0, 1])
        c = {o: float(np.mean(v)) for o, v in C.items()}; ok &= abs(c[0]) < .2 and abs(c[1]) < .2; msg.append(f"{'C++' if cpp else 'Python'}: {c[0]:.2f} with the same seed, {c[1]:.2f} with another one")
    return ok, "correlation at 1 K, L = 1, " + "; ".join(msg)

@check("V27-7", "own Ewald energy of the measured configuration with all periodic images, those of a spin itself included; control: exchange only")
def _():
    from equipoise.spin_ice import PyrochloreSpinIceModel as M
    rng = _rng(6); bad = []; n = 0; ctrl = 0.; w = 0.
    for box in ((1, 1, 1), (1, 2, 1), (2, 1, 2), (1, 1, 3)):
        r, d = _lattice(box); W0 = np.einsum("ia,ijab,jb->ij", d, _pairs(box), d); vol = float(np.prod(box))
        for N in ([0., 0., 0.], [1/3]*3, rng.uniform(0, 1, 3).tolist()):
            D = float(rng.uniform(.5, 1.6)); kw = dict(n_therm=3, n_meas=1, snapshot_stride=1, max_snapshots_per_T=1, seed=int(rng.integers(1 << 30))); q = {}
            for key, g in (("D", D), ("0", 0.)): q[key] = M(lx=box[0], ly=box[1], lz=box[2], J_global_K=0. if g else 3., D_dipolar_K=g, demag_factor=N).run_cmc([3.], **kw)
            s = np.array(q["D"]["sampled_sigmas_per_T"][0][0], float); own = .5*D*RNN3*float(s@(W0+4*math.pi/vol*(d*N)@d.T)@s)/len(r); got = q["D"]["energy_per_spin_K"][0]; n += 1; w = max(w, abs(got-own))
            if abs(got-own) > 1e-8: bad.append(f"{box}, N = {np.round(N, 2).tolist()}, D = {D:.2f} K: {got:.4f} K, own {own:.4f} K")
            s = np.array(q["0"]["sampled_sigmas_per_T"][0][0], float); t = s.reshape(-1, 4).sum(1); up = np.sum(t**2-4)/2; m0 = M(lx=box[0], ly=box[1], lz=box[2], J_global_K=3., D_dipolar_K=0.); dn = sum(((s[list(x)].sum())**2-4)/2 for x in m0.tet_spins[len(t):])
            ctrl = max(ctrl, abs(q["0"]["energy_per_spin_K"][0]-(up+dn)/len(r)))
    return not bad and ctrl < 1e-9, f"control: {ctrl:.0e}; {len(bad)} of {n} wrong, by up to {w:.4f} K per spin" + (f"; e.g. {'; '.join(bad[:2])}" if bad else "")

@check("V27-8", "own jackknife (10 bins) of M.B/|B| from the recorded configurations; C++ and Python return the same run (documented), also for the nearest-neighbour model")
def _():
    from equipoise.spin_ice import PyrochloreSpinIceModel as M
    rng = _rng(7); bad = []; n = c = 0; T = [8., 3., 1.2]
    for _k in range(3):
        B = rng.normal(size=3); B *= .5/np.linalg.norm(B); b = B/np.linalg.norm(B); m = M(lx=1, material_preset="dy2ti2o7", field_tesla=B); nm = 60; kw = dict(n_therm=20, n_meas=nm, seed=int(rng.integers(1 << 30)), snapshot_stride=1, max_snapshots_per_T=nm)
        for cpp in _backends():
            q = m.run_cmc(T, use_cpp=cpp, **kw); own = []
            for x in q["sampled_sigmas_per_T"]: v = np.array(x, float)@(m.easy_axes@b)/m.n_spins; j = np.array([np.delete(v.reshape(10, -1), i, 0).mean() for i in range(10)]); own.append(math.sqrt(.9*np.sum((j-j.mean())**2)))
            n += 1; e = np.abs(np.array(q["mag_parallel_err"])-own)
            if e.max() > 1e-9: i = int(e.argmax()); bad.append(f"error of M along B at {T[i]} K, {'C++' if cpp else 'Python'}: {q['mag_parallel_err'][i]:.4f}, own {own[i]:.4f}")
    if len(_backends()) == 2:
        for kw in (dict(material_preset="nn_spin_ice"), dict(J_global_K=float(np.round(rng.uniform(2, 4), 1)), D_dipolar_K=0.), dict(material_preset="dy2ti2o7")):
            for L in (1, 2):
                for _k in range(3):
                    s = int(rng.integers(1 << 30)); a, p = (M(lx=L, **kw).run_cmc([8., 2., .5], n_therm=20, n_meas=40, seed=s, use_cpp=x) for x in (True, False)); n += 1; c += 1
                    if not np.array_equal(a["final_sigmas_all_T"], p["final_sigmas_all_T"]) or np.abs(np.array(a["energy_per_spin_K"])-p["energy_per_spin_K"]).max() > 1e-9: bad.append(f"C++ and Python differ, L = {L}, {kw}")
    return not bad, f"{len(bad)} of {n} wrong" + ("" if c else " (no C++ extension: the comparison of the two engines was left out)") + (f"; e.g. {'; '.join(bad[:1]+bad[-1:])}" if bad else "")

@check("V27-9", "definitions: a saved file is found again; every preset that the help names exists; the kept configurations cover the run; a number is a number, also from NumPy; memory O(N) as documented")
def _():
    from equipoise.spin_ice import PyrochloreSpinIceModel as M, save_spin_ice_checkpoint as save, load_spin_ice_checkpoint as load, build_pyrochlore_oxygen_sites as sites, SPIN_ICE_MATERIAL_PRESETS as P
    rng = _rng(8); bad = []; m = M(lx=2); s = rng.choice([-1., 1.], m.n_spins); q = m.run_cmc([5., 2.], n_therm=1, n_meas=2)
    with tempfile.TemporaryDirectory() as t:
        p = pathlib.Path(t)/"state"
        try: r = save(p, m, q); assert pathlib.Path(r).exists(); assert np.array_equal(load(p)["final_sigmas_all_T"], q["final_sigmas_all_T"])
        except (OSError, AssertionError) as e: bad.append(f"checkpoint 'state' (no .npz) is not found again ({type(e).__name__})")
        r = save(pathlib.Path(t)/"b.npz", m, q); code, _o = _cli("spin-ice", "--lx", 1, "--ly", 2, "--lz", 4, "--temperatures", "5,2", "--n-therm", 1, "--n-meas", 2, "--checkpoint-in", r, "--json")
        if code == 0: bad.append("command line continues a 2x2x2 checkpoint as 1x2x4")
    text = re.search(r"Material preset \((.*?)\)", " ".join(_cli("spin-ice", "--help")[1].split())); names = [x.strip() for x in text.group(1).split(",")] if text else []
    miss = [x for x in names if x not in ("custom", "none") and x not in P]; bad += [f"help names the preset {x}, which does not exist" for x in miss]
    if not names: bad.append("no preset names found in the help")
    for cpp in _backends():
        nm = int(rng.integers(200, 255)); m1 = M(lx=1); a = m1.run_cmc([20.], n_therm=0, n_meas=nm, dense_low_t_corr=False, snapshot_stride=1, max_snapshots_per_T=nm, seed=int(rng.integers(1000)), use_cpp=cpp); rec = np.array(a["sampled_sigmas_per_T"][0]); keep = np.array(a["spin_corr_low_T"])
        last = max(np.flatnonzero((rec == keep[-1]).all(1)))
        if last < .9*nm: bad.append(f"kept configurations end at sweep {last+1} of {nm} ({'C++' if cpp else 'Python'})")
    ref = m.compute_local_fields(s, site="b_site", demag_factor=1.)["fields_T"]
    for v in (np.int64(1), np.float32(1)):
        try: ok = np.allclose(m.compute_local_fields(s, site="b_site", demag_factor=v)["fields_T"], ref, atol=1e-9)
        except Exception as e: ok = False
        if not ok: bad.append(f"demag_factor = {v!r} fails")
    for v in (float("nan"), -1.):
        try: m.compute_local_fields(s, site="b_site", demag_factor=v); bad.append(f"demag_factor = {v} is accepted")
        except ValueError: pass
    peak = []
    for L in (2, 4): mm = M(lx=L); tracemalloc.start(); sites(mm); peak.append(tracemalloc.get_traced_memory()[1]/1e6); tracemalloc.stop()
    if peak[1] > 16*peak[0]: bad.append(f"oxygen sites: {peak[0]:.1f} MB for 128 spins, {peak[1]:.0f} MB for 1024")
    return not bad, f"{len(bad)} wrong" + (f": {'; '.join(bad)}" if bad else "")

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
