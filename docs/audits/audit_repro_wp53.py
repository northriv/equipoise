#!/usr/bin/env python3
"""Acceptance checks V31-1 to V31-3 (work package WP53, see AUDIT_HANDOFF_WP53.md), written against main f15b27d
(spin_orbit_pairing, vdw_magnetism and lswt after the fixes of WP52).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp53.py [ID ...]
References: own calculations written for this file (gap equation and free energy of an own BdG matrix), closed formulas.
AUDIT_SEED=<integer> (default 31) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the check with at least three seeds. Do not tune the code or this file to make a check pass.
"""
import math, os, sys, time, warnings
import numpy as np
SEED = int(os.environ.get("AUDIT_SEED", "31"))
CHECKS = []
MUB = 5.7883817982e-2   # meV/T
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco
def _rng(k): return np.random.default_rng([SEED, 3100+k])
S0, SX, SY, SZ = np.eye(2), np.array([[0, 1.], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1., -1])
ISY = np.array([[0., 1.], [-1., 0.]])

class Own:
    """Own BdG of orbitals with an on-site singlet attraction U; R maps lattice vectors to spinor hopping matrices."""
    def __init__(s, R, n, kt, mu, U):
        k = np.arange(n)/n; s.m = len(R[0, 0]); s.kt, s.U = kt, U; H = np.zeros((n, n, s.m, s.m), complex)
        for (a, b), t in R.items(): H += np.exp(2j*np.pi*(k[:, None]*a+k[None]*b))[..., None, None]*t
        s.h = H-mu*np.eye(s.m); s.hole = -np.swapaxes(np.roll(s.h[::-1, ::-1], (1, 1), (0, 1)), -1, -2); s.e0 = s.solve(np.zeros(s.m//2))[0]
    def solve(s, d):   # free energy per cell and new gaps
        D = np.kron(np.diag(d), ISY); m = s.m; B = np.zeros((*s.h.shape[:2], 2*m, 2*m), complex); B[..., :m, :m] = s.h; B[..., m:, m:] = s.hole; B[..., :m, m:] = D; B[..., m:, :m] = D.conj().T
        e, v = np.linalg.eigh(B); F = np.einsum("ija,ijra,ijta->rt", .5*(1-np.tanh(np.clip(e/2/s.kt, -300, 300))), v[..., :m, :], v[..., m:, :].conj())/e.shape[0]/e.shape[1]
        return -.5*s.kt*np.logaddexp(0, -e/s.kt).sum(-1).mean()+np.sum(abs(np.asarray(d))**2)/s.U, np.array([-.5*s.U*(F[2*a, 2*a+1]-F[2*a+1, 2*a]) for a in range(m//2)])
    def state(s, d):
        d = np.asarray(d, complex)
        for _ in range(400):
            new = s.solve(d)[1]; stop = abs(new-d).max() < 1e-6; d = new
            if stop: break
        return s.solve(d)[0]-s.e0, d

@check("V31-1", "own calculation: gap equation and free energy of an own BdG matrix, started from equal and from opposite gaps on the two layers, and the normal state. Definition: the state returned by run_spinful_nambu_bdg is the one of lowest free energy")
def _():
    from equipoise.abinitio import WannierTightBinding
    from equipoise.spin_orbit_pairing import SpinorTightBinding, run_spinful_nambu_bdg as bdg
    rng = _rng(1); n = 12; bad = []; out = []; case = tries = 0
    while case < 4:
        tries += 1; assert tries < 40, "no suitable field found"
        t = rng.uniform(90, 110); mu = rng.uniform(-70, -50); f = rng.uniform(.98, 1.02); two = case < 2
        if two:          # two layers with opposite Rashba coupling, field along z: the layers prefer opposite gaps
            al, tp, U, kt = rng.uniform(55, 65), rng.uniform(27, 33), 217.*f, 6.; A = np.diag([1., -1]); Zm = np.kron(np.eye(2), SZ); fields = rng.permutation(np.linspace(34, 50, 9)); name = "opposite Rashba"
            T1, T2 = -t*np.eye(4)+.5j*al*np.kron(A, SY), -t*np.eye(4)-.5j*al*np.kron(A, SX); H00 = tp*np.kron(SX, S0)
        else:            # one orbital without spin-orbit coupling: superconducting solutions beyond the first-order critical field
            U, kt = 200.*f, 3.; T1 = T2 = -t*S0+0j; H00, Zm = 0*S0, SZ; fields = rng.permutation(np.linspace(18, 27, 10)); name = "one orbital"
        N = len(H00)
        for h in fields:   # a field (chosen with the own calculation only) where the start from equal gaps does not lead to the lowest state
            R = {(0, 0): H00-h*Zm+0j, (1, 0): T1, (-1, 0): T1.conj().T, (0, 1): T2, (0, -1): T2.conj().T}; own = Own(R, n, kt, mu, U)
            sol = [own.state(np.full(N//2, .1*U)), (0., np.zeros(N//2))]+([own.state([.1*U, -.1*U])] if two else []); lo = min(sol, key=lambda x: x[0])
            if sol[0][0]-lo[0] > 5e-3: break
        else: continue
        case += 1
        w = WannierTightBinding(num_wann=N, r_vectors=np.array([(*r, 0) for r in R]), ndegen=np.ones(5, dtype=int), h_r_meV=np.array(list(R.values()), dtype=complex), orbital_site_indices=[i//2 for i in range(N)], orbital_labels=[f"o{i}" for i in range(N)], spinor=True)
        stb = SpinorTightBinding(wtb=w, num_spatial_orbitals=N//2, spatial_site_indices=tuple(range(N//2)), spatial_orbital_labels=tuple(f"p{i}" for i in range(N//2)))
        b = bdg(stb, pairing_u_attr_meV=U, nk=n, kT=kt, mu=mu, max_iter=1500, tol=1e-9); g = np.array([b.delta_k[0, 0][2*a, 2*a+1] for a in range(N//2)]); e = own.solve(g)[0]-own.e0
        show = lambda x: np.round((x*np.exp(-1j*np.angle(x[0]))).real, 2).tolist()   # common phase removed
        bad.append(not e <= lo[0]+1e-6); out.append(f"{name}, h = {h:.1f}: gaps {show(g)}, energy {e:+.4f} meV (lowest {lo[0]:+.4f}, gaps {show(lo[1])})")
    return not any(bad), f"{sum(bad)} of {len(bad)} wrong; " + "; ".join(out)

@check("V31-2", "analytic: two-sublattice antiferromagnet with weak easy axis: spin-flop at g mu_B B = 2 S sqrt(K (z J - K)), where the spins turn by 90 degrees. In a field tilted by much more than K / (z J) the spins turn continuously and there is no first-order transition")
def _():
    from equipoise import vdw_magnetism as v
    rng = _rng(2); bad = []; out = []
    for case in range(3):
        lat, z = ("honeycomb", 3) if case % 2 == 0 else ("square", 4); S = [1., 1.5, 2., 2.5][rng.integers(4)]; J = rng.uniform(1, 2); K = z*J*(rng.uniform(1e-4, 3e-4) if case < 2 else rng.uniform(1.5e-3, 2.5e-3)); Bf = S*math.sqrt(K*(z*J-K))/MUB; psi = 0. if case < 2 else rng.uniform(.015, .025)
        F = [0., Bf*rng.uniform(.6, .8), Bf*rng.uniform(1.4, 1.8)]
        got = v.scan_vdw_metamagnetic_field(v.VdWLayerSpec(lattice=lat, spin_s=S, j1_iso_meV=J, sia_D_meV=-K/(1-1/(2*S))), n_layers=1, interlayer_spec=v.VdWInterlayerSpec(j_perp_iso_meV=0.), fields_T=F, field_axis=(math.sin(psi), 0., math.cos(psi)))["transition_fields_T"]
        tol = (F[2]-F[1])/64; right = [Bf] if case < 2 else []; bad.append(len(got) != len(right) or any(not abs(a-b) <= tol for a, b in zip(got, right)))
        out.append(f"{lat}, S={S:g}, K/zJ={K/z/J:.1e}, tilt {psi:.3f}: {[round(float(x), 3) for x in got]} (right {[round(x, 3) for x in right]})")
    return not any(bad), f"{sum(bad)} of {len(bad)} wrong; " + "; ".join(out)

@check("V31-3", "analytic: isotropic two-sublattice antiferromagnet in a field: both spins have the component g mu_B B / (2 z J S) along the field, and the lowest magnon energy at q = 0 is zero (rotation about the field). The torque on every spin vanishes")
def _():
    from equipoise import vdw_magnetism as v
    rng = _rng(3); bad = []; out = []
    for case in range(4):
        lat, z = ("honeycomb", 3) if case % 2 == 0 else ("square", 4); S = [1., 1.5, 2., 2.5][rng.integers(4)]; J = rng.uniform(1, 2); B = rng.uniform(.7, 2.5); u = rng.normal(size=3); u /= np.linalg.norm(u); sp, it = v.VdWLayerSpec(lattice=lat, spin_s=S, j1_iso_meV=J), v.VdWInterlayerSpec(j_perp_iso_meV=0.)
        g = v.build_vdw_multilayer_lswt(sp, n_layers=1, interlayer_spec=it, periodic_c=False, field_T=B*u).find_classical_ground_state(n_restarts=8, seed=42); gap = float(v.scan_vdw_metamagnetic_field(sp, n_layers=1, interlayer_spec=it, fields_T=[B], field_axis=u)["magnon_gap_gamma_meV"][0])
        c = g["spin_dirs"]@u; right = 2*MUB*B/(2*z*J*S); tq = float(g["max_torque_norm_meV"]); ok = abs(c-right).max() <= 1e-6 and tq <= 1e-9 and abs(gap) <= 1e-3*2*MUB*B; bad.append(not ok)
        out.append(f"{lat}, S={S:g}, {B:.2f} T: components {np.round(c, 4).tolist()} (right {right:.4f}), largest torque {tq:.0e} meV, gap {gap:.4f} meV")
    return not any(bad), f"{sum(bad)} of {len(bad)} wrong; " + "; ".join(out)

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
