#!/usr/bin/env python3
"""Acceptance checks V30-1 to V30-4 (work package WP52, see AUDIT_HANDOFF_WP52.md), written against main b03539a
(spin_crossover, vdw_magnetism, spin_orbit_pairing and their cross-check after the fixes of WP51).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp52.py [ID ...]
References: own calculations written for this file (linear response of a BdG matrix, sum over all states of four ions), closed formulas.
AUDIT_SEED=<integer> (default 30) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the check with at least three seeds. Do not tune the code or this file to make a check pass.
V30-4 runs one cross-check suite and needs about one and a half minutes; the others need a few seconds to half a minute.
"""
import math, os, sys, time, warnings
import numpy as np
SEED = int(os.environ.get("AUDIT_SEED", "30"))
CHECKS = []
KB, MUB = 8.617333262145e-2, 5.7883817982e-2   # meV/K, meV/T
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco
def _rng(k): return np.random.default_rng([SEED, 3000+k])
S0, SX, SY, SZ = np.eye(2), np.array([[0, 1.], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1., -1])
def fd(x): return .5*(1-np.tanh(np.clip(x, -700, 700)/2))

@check("V30-1", "own calculation: two orbitals with their own hopping and spin-orbit coupling, the same on-site attraction U on both (as in run_spinful_nambu_bdg). Pair susceptibility chi_ab from the linear response of an own BdG matrix; T_c is at U * (largest eigenvalue of chi_ab) = 1. Definition: with the returned U the gap of run_spinful_nambu_bdg opens at kT_c0")
def _():
    from equipoise.abinitio import WannierTightBinding
    from equipoise.spin_orbit_pairing import SpinorTightBinding, compute_ising_pauli_critical_field as f, run_spinful_nambu_bdg as bdg
    rng = _rng(1); n = 16; k = np.arange(n)/n; bad = []; out = []
    for case in range(3):
        t = np.array([rng.uniform(85, 115), rng.uniform(45, 65)]); so = np.array([rng.uniform(60, 90), 0.]) if case % 2 == 0 else np.array([0., rng.uniform(60, 90)])
        eb, hy, mu, kc = rng.uniform(-10, 10), rng.uniform(3, 8), rng.uniform(-70, -40), rng.uniform(18, 24); ke = kc*rng.uniform(.4, .55); T = np.kron(np.diag(-t), S0); L = .5j*np.kron(np.diag(so), SZ); H0 = np.kron(np.array([[0, hy], [hy, eb]]), S0)
        R = {(0, 0, 0): H0, (1, 0, 0): T-L, (-1, 0, 0): T+L, (0, 1, 0): T, (0, -1, 0): T}
        s = SpinorTightBinding(wtb=WannierTightBinding(num_wann=4, r_vectors=np.array(list(R)), ndegen=np.ones(5, int), h_r_meV=np.array(list(R.values()), complex), orbital_site_indices=[0, 0, 1, 1], orbital_labels=["a+", "a-", "b+", "b-"], spinor=True), num_spatial_orbitals=2, spatial_site_indices=(0, 1), spatial_orbital_labels=("a", "b"))
        cx, sx, cy = np.cos(2*np.pi*k)[:, None, None, None], np.sin(2*np.pi*k)[:, None, None, None], np.cos(2*np.pi*k)[None, :, None, None]
        def lam(h, kT, d=1e-4):
            H = H0+2*T*(cx+cy)+sx*np.kron(np.diag(so), SZ)-mu*np.eye(4)-h*np.kron(S0, SX); Hm = H0+2*T*(cx+cy)-sx*np.kron(np.diag(so), SZ)-mu*np.eye(4)-h*np.kron(S0, SX); c = np.zeros((2, 2))
            for b in (0, 1):
                D = np.zeros((4, 4), complex); D[2*b, 2*b+1], D[2*b+1, 2*b] = d, -d; B = np.zeros((n, n, 8, 8), complex); B[..., :4, :4], B[..., 4:, 4:], B[..., :4, 4:], B[..., 4:, :4] = H, -np.swapaxes(Hm, -1, -2), D, D.conj().T
                e, v = np.linalg.eigh(B); F = np.einsum("ija,ijra,ijta->rt", fd(e/kT), v[..., :4, :], v[..., 4:, :].conj())/n**2
                for a in (0, 1): c[a, b] = -.5*(F[2*a, 2*a+1]-F[2*a+1, 2*a]).real/d
            return np.linalg.eigvalsh((c+c.T)/2)[-1]
        l0 = lam(0., kc); lo, hi = 0., 8*kc
        while lam(hi, ke) > l0: lo, hi = hi, 2*hi
        for _i in range(20):
            m = (lo+hi)/2; lo, hi = (m, hi) if lam(m, ke) > l0 else (lo, m)
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); r = f(s, kT_c0=kc, kT_eval=ke, mu=mu, nk=n)
        U, h = r["u_attr_calibrated_meV"], r["zeeman_hc2_meV"]; g = [bdg(s, pairing_u_attr_meV=U, nk=n, kT=x*kc, mu=mu, max_iter=1500, tol=1e-7).max_gap_meV/kc for x in (.95, 1.05)]
        ok = abs(U*l0-1) < 1e-3 and abs(h/lo-1) < 3e-3 and g[0] > .1 and g[1] < 1e-2; bad += [] if ok else [case]; out.append(f"U {U:.1f} (right {1/l0:.1f}), critical field {h:.2f} meV (right {lo:.2f}), gap at 0.95 / 1.05 T_c0 {g[0]:.2f} / {g[1]:.2f} kT_c0")
    return not bad, f"{len(bad)} of 3 models wrong; "+"; ".join(out)

@check("V30-2", "own calculation: four ions on a ring, all 2S+1 states of the high-spin ion, moment g mu_B m, exchange J (m/S)(m'/S). At low temperature the antiferromagnetic exchange is overcome at the field where the two energies are equal, S g mu_B B = 2 J. A clear refusal (ValueError) of field and exchange together is also accepted")
def _():
    from equipoise import spin_crossover as s
    rng = _rng(2); bad = []; out = []
    for S in (1., 1.5, 2.):
        J = rng.uniform(.4, .8); kT = rng.uniform(.08, .12)*J; T = kT/KB; m = np.arange(-S, S+.1); c = np.array(np.meshgrid(*[m]*4, indexing="ij")).reshape(4, -1); ex = J*sum(c[i]*c[(i+1) % 4] for i in range(4))/S**2; M = c.sum(0)
        def own(B): e = ex-2*MUB*B*M; w = np.exp(-(e-e.min())/kT); return float(w@np.abs(M))/float(w.sum())/4/S
        sp = s.LatticeSCOSpec(model=s.SpinCrossoverModel(s.SpinStateSpec("L", 0., 1, 0., 46.), s.SpinStateSpec("H", S, 1, -300., 52.)), l1=2, l2=2, j_magnetic_meV=J)
        def code(B): return s.exact_enumerate_2d_sco_cluster(sp, T, 0., B)["abs_m_uniform"]
        def half(fn):
            lo, hi = 0., 60*J/MUB/S
            for _i in range(30): x = (lo+hi)/2; lo, hi = (x, hi) if fn(x) < .5 else (lo, x)
            return lo
        try: b, o = half(code), half(own)
        except ValueError: out.append(f"S={S}: refused"); continue
        bad += [] if abs(b/o-1) < .1 else [S]; out.append(f"S={S:g}, J={J:.2f} meV, {T:.2f} K: half of the saturation at {b:.2f} T (right {o:.2f}, 2J/(S g mu_B) = {J/S/MUB:.2f})")
    return not bad, f"{len(bad)} of 3 wrong; "+"; ".join(out)

@check("V30-3", "closed form: antiferromagnetic bilayer with easy axis K S_z^2 per spin and field along the axis: spin-flop at g mu_B B = 2 S sqrt(K (J - K)); one transition, also when the first field interval is more than four times the spin-flop field")
def _():
    from equipoise import vdw_magnetism as v
    rng = _rng(3); bad = []; out = []
    for S in (1., 1.5, 2.):
        J = rng.uniform(.2, .4); K = J*rng.uniform(.02, .05); Bf = S*math.sqrt(K*(J-K))/MUB; b = rng.uniform(4.3, 5.)*Bf; D = -K/(1-1/(2*S))
        r = v.scan_vdw_metamagnetic_field(v.VdWLayerSpec(lattice="square", spin_s=S, j1_iso_meV=-.05, sia_D_meV=D), n_layers=2, interlayer_spec=v.VdWInterlayerSpec(j_perp_iso_meV=J), fields_T=[0., b, 2*b])["transition_fields_T"]
        ok = len(r) == 1 and abs(r[0]-Bf) <= b/32; bad += [] if ok else [S]; out.append(f"S={S:g}, fields 0, {b:.1f}, {2*b:.1f} T: {[round(float(x), 2) for x in r]} (right [{Bf:.2f}])")
    return not bad, f"{len(bad)} of 3 wrong; "+"; ".join(out)

@check("V30-4", "negative control: the cross-check suite vdw_sco_magnetism_and_spin_orbit_pairing must fail when the single-layer spin-wave model loses the quantum factor 1 - 1/(2S) of the single-ion anisotropy (its reference is a closed formula)")
def _():
    from equipoise import cross_check as c, vdw_magnetism as v
    f = v.build_vdw_multilayer_lswt; hit = []
    def g(spec, **k):
        if k.get("n_layers", 1) == 1 and spec.sia_D_meV != 0.: k["single_ion_renormalization"] = "classical_large_s"; hit.append(1)
        return f(spec, **k)
    v.build_vdw_multilayer_lswt = g
    try: r = c._suite_vdw_sco_magnetism_and_spin_orbit_pairing(42)
    finally: v.build_vdw_multilayer_lswt = f
    return bool(hit) and not r.passed, f"broken model used {len(hit)} times, suite says passed = {r.passed}"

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
