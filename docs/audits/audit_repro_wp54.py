#!/usr/bin/env python3
"""Acceptance checks of the series V32 (work package WP54, see AUDIT_HANDOFF_WP54.md), written against main e81e980
(first audit of the modules that were never audited as a whole, and the BdG solver after WP53).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp54.py [ID ...]
References: own calculations written for this file (exact diagonalisation, enumeration, spin waves, BdG), closed formulas.
AUDIT_SEED=<integer> (default 32) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the check with at least three seeds. Do not tune the code or this file to make a check pass.
"""
import math, os, sys, time, warnings
import numpy as np
SEED = int(os.environ.get("AUDIT_SEED", "32"))
CHECKS = []
MUB = 5.7883817982e-2   # meV/T
KB = 8.617333262e-2   # meV/K
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco
def _rng(k): return np.random.default_rng([SEED, 3200+k])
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
    def state(s, d, it=400):
        d = np.asarray(d, complex)
        for _ in range(it):
            new = s.solve(d)[1]; stop = abs(new-d).max() < 1e-6; d = new
            if stop: break
        return s.solve(d)[0]-s.e0, d

@check("V32-1", "own calculation: gap equation and free energy of an own BdG matrix; one orbital: minimum over a grid of gaps, four layers: best of many starts. Definition: run_spinful_nambu_bdg returns the state of lowest free energy")
def _():
    from equipoise.abinitio import WannierTightBinding
    from equipoise.spin_orbit_pairing import SpinorTightBinding, run_spinful_nambu_bdg as bdg
    rng = _rng(1); bad = []; out = []
    def module(R, n, kt, mu, U):
        N = len(R[0, 0]); w = WannierTightBinding(num_wann=N, r_vectors=np.array([(*r, 0) for r in R]), ndegen=np.ones(5, dtype=int), h_r_meV=np.array(list(R.values()), dtype=complex), orbital_site_indices=[i//2 for i in range(N)], orbital_labels=[f"o{i}" for i in range(N)], spinor=True)
        stb = SpinorTightBinding(wtb=w, num_spatial_orbitals=N//2, spatial_site_indices=tuple(range(N//2)), spatial_orbital_labels=tuple(f"p{i}" for i in range(N//2)))
        b = bdg(stb, pairing_u_attr_meV=U, nk=n, kT=kt, mu=mu, max_iter=800); return np.array([b.delta_k[0, 0][2*a, 2*a+1] for a in range(N//2)])
    for case in range(3):      # one orbital, strong attraction, Zeeman energy below the first-order critical field (found with the own calculation)
        t = rng.uniform(90, 110); U = t*rng.uniform(4.5, 7.5); mu = -t*rng.uniform(.5, 2.); T = -t*S0+0j; R = {(0, 0): 0*S0+0j, (1, 0): T, (-1, 0): T, (0, 1): T, (0, -1): T}; ds = np.linspace(0, .55*U, 34)
        en = lambda own: np.array([own.solve(np.array([x]))[0]-own.e0 for x in ds]); d0 = ds[np.argmin(en(Own(R, 12, 3., mu, U)))]
        for f in (.62, .55, .5):
            R[0, 0] = -f*d0*SZ+0j; own = Own(R, 12, 3., mu, U); e = en(own)
            if e.min() < -.5: break
        g = module(R, 12, 3., mu, U); eg = own.solve(g)[0]-own.e0; bad.append(not eg <= e.min()+1e-3*abs(e.min())); out.append(f"one orbital U/t={U/t:.1f}, h={f*d0:.0f} meV: gap {abs(g[0]):.0f} meV, energy {eg:+.2f} (lowest {e.min():+.2f} at gap {ds[np.argmin(e)]:.0f})")
    t, al, tp, U, h, kt, mu = 100., rng.uniform(55, 65), rng.uniform(10, 14), rng.uniform(225, 240), rng.uniform(40, 44), 3.2, rng.uniform(-62, -55)   # four layers, alternating Rashba coupling
    A = np.diag((-1.)**np.arange(4)); H0 = np.kron(np.diag(np.full(3, tp), 1)+np.diag(np.full(3, tp), -1), S0)-h*np.kron(np.eye(4), SZ)+0j; T1 = -t*np.eye(8)+.5j*al*np.kron(A, SY); T2 = -t*np.eye(8)-.5j*al*np.kron(A, SX); R = {(0, 0): H0, (1, 0): T1, (-1, 0): T1.conj().T, (0, 1): T2, (0, -1): T2.conj().T}; own = Own(R, 6, kt, mu, U)
    lo = min([own.state(U*np.array(s)*q, 150) for s in ((.25, .25, .25, .25), (.25, -.25, .25, -.25), (.25, -.05, .05, -.25), (.05, -.25, .25, -.05)) for q in (1, .4)]+[(0., np.zeros(4))], key=lambda x: x[0]); g = module(R, 6, kt, mu, U); eg = own.solve(g)[0]-own.e0
    bad.append(not eg <= lo[0]+1e-3); out.append(f"four layers h={h:.1f} meV: energy {eg:+.4f} (own search {lo[0]:+.4f})")
    return not any(bad), f"{sum(bad)} of {len(bad)} wrong; " + "; ".join(out)

@check("V32-2", "analytic: triangular antiferromagnet between the 1/3 plateau and saturation, V state: 2 sin a = sin b, 2 cos a + cos b = h / (3 J S)")
def _():
    from equipoise.lswt import build_triangular_3sublattice_crystal_lswt as f
    rng = _rng(2); bad = []; out = []
    for _ in range(3):
        J, S = rng.uniform(.5, 3), [.5, 1., 1.5][rng.integers(3)]; m = rng.uniform(1.2, 2.8); a, b = math.acos((m*m+3)/(4*m)), math.acos((m*m-3)/(2*m)); right = np.sort([math.cos(a), math.cos(a), math.cos(b)])
        n = f(J_meV=J, field_z_meV=3*J*S*m, spin_s=S, state="V")[1]; got = np.sort(n[:, 2]); flat = np.linalg.svd(n)[1][-1]; bad.append(not (abs(got-right).max() < 1e-6 and flat < 1e-6)); out.append(f"h/h_1/3={m:.2f}: n_z {np.round(got, 3).tolist()} (right {np.round(right, 3).tolist()}), out of plane {flat:.3f}")
    return not any(bad), f"{sum(bad)} of {len(bad)} wrong; " + "; ".join(out)

@check("V32-3", "literature: linear spin-wave energy and moment of the S = 1/2 square (-0.6579 J, 0.3034) and triangular (-0.5388 J, 0.2387) Heisenberg antiferromagnets; the mesh leaves the moment up to 0.02 high")
def _():
    import equipoise as eq
    from equipoise.lswt import run_lswt_experiment as run
    rng = _rng(3); bad = []; out = []
    for fam, L, E, M in (("square", int(rng.choice([2, 4])), -.65795, .3034), ("triangular", 3, -.53880, .2387)):
        J = rng.uniform(.5, 2.); sp = eq.SpinModelSpec(family="triangular_2d", l1=L, l2=L, J=J, boundary="torus") if fam == "triangular" else eq.CrystalSpinGraph.from_unit_cell([[1., 0.], [0., 1.]], [[0., 0.]], [(0, 0, (1, 0), J), (0, 0, (0, 1), J)], shape=(L, L), bc="periodic").to_spec(); r = run(sp); m = r["mean_ordered_spin_length_t0"]; e = r["energy_per_spin"]/J
        bad.append(not (abs(e-E) < 1e-3 and m is not None and -.002 < m-M < .02 and r["one_over_s_order_valid"] and not any("melted" in w for w in r["warnings"]))); out.append(f"{fam} {L}x{L}: energy {e:.4f} J (right {E:.4f}), moment {m:.4g} (right {M})")
    return not any(bad), f"{sum(bad)} of {len(bad)} wrong; " + "; ".join(out)

@check("V32-4", "analytic: Heisenberg ferromagnet (invariant under rotations of all spins) with the field along c*: the unpolarised neutron intensity of the two magnons is g^2 S / 2 at every q in the plane")
def _():
    from equipoise.lswt import build_honeycomb_jkgamma_crystal_lswt as f
    rng = _rng(4); J, g, S = rng.uniform(.5, 3), rng.uniform(1.8, 2.3), [.5, 1.][rng.integers(2)]; m, n = f(J_meV=-J, K_meV=0., Gamma_meV=0., J3_meV=0., field_tesla=5., theta_deg=0., g_ab=g, g_c=g, spin_s=S)
    p = rng.uniform(0, 2*np.pi, 5); q = np.c_[rng.uniform(.5, 3, 5)*np.array([np.cos(p), np.sin(p)]), np.zeros((2, 0))].T; q = np.c_[q, np.zeros(5)]; r = m.solve_spectrum(q, spin_dirs=n); I = np.asarray(r["ins_unpolarized_mode_weights_muB2"]).sum(1)
    return bool(abs(I/(g*g*S/2)-1).max() < 1e-6), f"intensity per spin / (g^2 S / 2) at 5 momenta: {np.round(I/(g*g*S/2), 3).tolist()} (right 1)"
@check("V32-5", "own calculation: exact diagonalisation of one spin S with K (S_z)^2 in a field along x (no magnons between sites, so LSWT must give the energy up to order S^0)")
def _():
    from equipoise.lswt import LinearSpinWaveModel
    rng = _rng(5); bad = []; out = []
    for S in (5., 10., 20.):
        K = rng.uniform(.5, 2); h = K*S*rng.uniform(3., 5.); m = np.arange(S, -S-1, -1); sp = np.diag(np.sqrt(S*(S+1)-m[1:]*(m[1:]+1)), 1); Sx = (sp+sp.T)/2; ex = np.linalg.eigvalsh(K*np.diag(m*m)-h*Sx)[0]
        L = LinearSpinWaveModel(1, [], spin_lengths=S, onsite_anisotropy_meV=np.diag([0, 0, K]), eff_field_meV=(h, 0, 0), single_ion_renormalization="classical_large_s"); e = L.solve_spectrum([[0., 0, 0]], spin_dirs=[[1., 0, 0]])["lswt_ground_energy_per_spin_meV"]
        bad.append(not abs(e-ex) < .1*K); out.append(f"S={S:g}, K={K:.2f}, h={h:.1f} meV: {e:.3f} (exact {ex:.3f})")
    return not any(bad), f"{sum(bad)} of {len(bad)} wrong; " + "; ".join(out)

@check("V32-6", "analytic: (a) detailed balance of the neutron intensity of one spin in a field; (b) one-magnon energies of the triangular ferromagnet with Dzyaloshinskii-Moriya coupling on a 2 x 2 torus, or a warning; (c) the state returned by state='auto' has the lowest classical energy")
def _():
    from equipoise.lswt import LinearSpinWaveModel, build_triangular_3sublattice_crystal_lswt as tri, build_kagome_3sublattice_crystal_lswt as kag
    import equipoise as eq
    rng = _rng(6); out = []; w, T = rng.uniform(.8, 1.5), rng.uniform(10, 25); m = LinearSpinWaveModel(1, [], spin_lengths=.5, eff_field_meV=(0, 0, w)); I = np.asarray(m.solve_spectrum([[0, 0, .3]], spin_dirs=[[0, 0, 1.]], temperature_K=T, omega_grid_meV=[-w, w])["ins_intensity_muB2_per_meV"])[0]
    a = abs(I[0]/I[1]/math.exp(-w/KB/T)-1) < 1e-3; out.append(f"gain/loss {I[0]/I[1]:.4f} (right {math.exp(-w/KB/T):.4f})")
    D = rng.uniform(.2, .4); q = np.r_[rng.uniform(.3, 1, 2), 0]; A1, A2 = np.array([1., 0, 0]), np.array([.5, .75**.5, 0]); M = LinearSpinWaveModel.from_spec(eq.SpinModelSpec(family="triangular_2d", l1=2, l2=2, J=-1., Dm=(0, 0, D), boundary="torus", B_cubic=(0, 0, 2.))); r = M.solve_spectrum([q], spin_dirs=np.tile([0, 0, 1.], (4, 1)))
    B = 2*np.pi*np.linalg.inv(np.array([A1[:2], A2[:2]])).T; ref = np.sort([M.eff_field_meV[0][2]+sum(1-math.cos(k@d)+D*math.sin(k@d) for d in (A1, A2-A1, -A2)) for i in (0, 1) for j in (0, 1) for k in [q+np.r_[(i*B[0]+j*B[1])/2, 0]]]); dev = abs(np.sort(r["omegas_meV"][0])-ref).max(); b = dev < 1e-6 or len(r["warnings"]) > 0; out.append(f"2x2 torus with D={D:.2f}: largest error {dev:.3f} meV, warnings {len(r['warnings'])}")
    c = []
    for nm, f, kw in (("triangular", tri, dict(Jz_meV=.9*(jz := rng.uniform(.5, 1.05)), field_z_meV=1.35*jz*rng.uniform(.4, .9))), ("kagome", kag, dict(Dm_z_meV=-rng.uniform(.1, .3), field_z_meV=rng.uniform(.5, 1.5))), ("kagome", kag, dict(Dm_z_meV=.25, field_z_meV=rng.uniform(3.05, 3.2)))):
        L, n = f(**kw); e = L.coherent_state_energy_and_molecular_field(n)[0]/3; g = L.find_classical_ground_state(n_restarts=10)["energy_per_spin_meV"]; c.append(e <= g+1e-6); out.append(f"{nm} { {k: round(v, 2) for k, v in kw.items()} }: energy {e:.4f} (lowest {g:.4f})")
    return bool(a and b and all(c)), "; ".join(out)

@check("V32-7", "own calculation: density correlation of free magnons on the honeycomb lattice at low temperature, 1/T1 = pi hbar (gamma_n A g)^2 rho^2 k T / (exp(Delta/kT) - 1), one magnon = g mu_B. Definition: no divergence at the crossover below the saturation field")
def _():
    from equipoise.bec_qcp import Quasi2DMagnonBECModel
    rng = _rng(7); m = Quasi2DMagnonBECModel(J_perp_meV=0.); hb = 6.582119569e-13; bad = []; out = []
    for _ in range(3):
        T = rng.uniform(.25, .5); D = rng.uniform(.06, .15); right = math.pi*hb*(2*math.pi*4.1765e6*m.cl35_hyperfine_offdiag_T_per_muB*m.g_field)**2*m.dos_2d_band_edge_per_meV**2*KB*T/math.expm1(D/KB/T); got = m.cl35_nmr_t1_rate_s_inv(T, 6.2, D); bad.append(not abs(got/right-1) < .15); out.append(f"T={T:.2f} K, gap {D:.3f} meV: {got:.3g} /s (right {right:.3g})")
    q = Quasi2DMagnonBECModel(); T = rng.uniform(.8, 1.2); H = rng.uniform(4.9, 5.2); R = q.scan_phase_diagram([T], [H, 6.0]); r = np.asarray(R.cl35_nmr_inv_T1_s_inv)[0]; ratio = r[0]/r[1]
    bad.append(not (ratio < 10 or not np.isfinite(ratio))); out.append(f"T={T:.2f} K: rate at {H:.2f} T / rate at 6.0 T = {ratio:.3g} (quantum Monte Carlo of the package: about 1.3)")
    return not any(bad), f"{sum(bad)} of {len(bad)} wrong; " + "; ".join(out)

@check("V32-8", "independent implementation: exact diagonalisation of a 12-site honeycomb cluster (function of the package). Analytic: thermodynamic functions at T > 0 are continuous in J_perp and smooth in the field")
def _():
    from equipoise.bec_qcp import Quasi2DMagnonBECModel as Q, exact_honeycomb_cluster_thermodynamics as ed
    rng = _rng(8); T = rng.uniform(2., 3.); H = rng.uniform(4.6, 5.3); a, b, c = Q(), Q(J_perp_over_J=1e-12), Q(J_perp_meV=0.); g = a.g_field; n = lambda m: .5-m.point_state(T, H).spin_polarization; ex = .5-ed([T], [H], l1=3)["magnetization_muB_per_ion"][0][0]/3.68
    d = .02; x = [a.point_state(T, a.saturation_field_T+s*d).dM_dH_muB_per_T for s in (-1, 1)]; jump = x[0]/x[1]-1; ok = abs(n(b)-n(c)) < .01*n(c) and abs(jump) < .06 and abs(n(a)-ex) < .1*ex
    return bool(ok), f"T={T:.2f} K, {H:.2f} T: magnon density {n(a):.4f} (default), {n(b):.4f} (J_perp = 1e-12 J), {n(c):.4f} (J_perp = 0), exact 12 sites {ex:.4f}; dM/dH jumps by {100*jump:.1f} % at the saturation field"

@check("V32-9", "literature: Prokof'ev, Ruebenacker and Svistunov, PRL 87, 270402 (2001): k T_BKT = pi mu / (g ln(13.2 / g)), g = m U / hbar^2 (the formula in the docstring)")
def _():
    from equipoise.bec_qcp import Quasi2DMagnonBECModel
    rng = _rng(9); m = Quasi2DMagnonBECModel(); bad = []; out = []
    for H in m.saturation_field_T-rng.uniform(.05, .9, 3):
        T = m.estimate_2d_bkt_temperature_K(H); g = 2*math.pi*m.dos_2d_band_edge_per_meV*m.effective_2d_t_matrix_u_meV(T, H); right = math.pi*m.g_mub_meV_per_T*(m.saturation_field_T-H)/(g*math.log(13.2/g))/KB; bad.append(not abs(T/right-1) < .01); out.append(f"{H:.2f} T: {T:.3f} K (formula at this g = {g:.2f}: {right:.3f} K)")
    return not any(bad), f"{sum(bad)} of {len(bad)} wrong; " + "; ".join(out)

@check("V32-10", "self-consistency: magnon thermal Hall conductivity at the default mesh against the extrapolation (1 / nk^2) from nk = 32 and 64")
def _():
    from equipoise.lswt import build_honeycomb_jkgamma_crystal_lswt as f
    from equipoise.thermal_hall import compute_magnon_thermal_hall as hall
    rng = _rng(10); th = rng.uniform(55, 65); m, n = f(theta_deg=th, field_tesla=rng.uniform(13, 15)); T = [8., 10., 15., 30.]; v = lambda **k: np.asarray(hall(m, T, spin_dirs=n, **k).kappa_xy_over_T_over_kappa0)
    r = hall(m, T, spin_dirs=n); d = np.asarray(r.kappa_xy_over_T_over_kappa0); a, b = v(nk=32), v(nk=64); right = (4*b-a)/3; flagged = any("converge" in w or "nk" in w for w in r.warnings); err = abs(d-right).max()/abs(right).max()
    return bool(err < .02 or flagged), f"RuCl3 defaults, theta={th:.0f}: {np.round(d, 4).tolist()} at 8, 10, 15, 30 K (extrapolated {np.round(right, 4).tolist()}); warning {flagged}"

@check("V32-11", "literature: SrCu2(BO3)2 has c = 6.65 A with two CuBO3 layers per cell (4.1 g/cm^3), so the layer spacing is 3.32 A. Analytic: kappa_xy of a cluster does not depend on the unit of length")
def _():
    import inspect
    from equipoise import thermal_hall as th
    d = inspect.signature(th.ShastrySutherlandTriplonThermalHall.__init__).parameters["interlayer_spacing_angstrom"].default
    J = -np.eye(3)+np.array([[0, .3, 0], [-.3, 0, 0], [0, 0, 0]]); r = np.array([[0, 0], [1, 0], [.5, .75**.5]]); s = _rng(11).uniform(.2, .6); v = [th.compute_open_cluster_kubo_thermal_hall(r*x, [(0, 1, J), (1, 2, J), (2, 0, J)], [6.], eff_field_meV=(0, 0, .4)).two_me_over_T_over_kappa0[0] for x in (1., s)]
    return bool(d is not None and abs(d-3.325) < .05 and abs(v[1]/v[0]-1) < 1e-6), f"default spacing {d} A; triangle with side 1 and {s:.2f}: {v[0]:.5f}, {v[1]:.5f}"
def _bose(L, N, nmax, t, U, V, bc):
    """Own exact diagonalisation of the extended Bose-Hubbard chain in the N-particle sector: states and eigenvalues."""
    import itertools
    st = [c for c in itertools.product(range(nmax+1), repeat=L) if sum(c) == N]; ix = {c: i for i, c in enumerate(st)}; H = np.zeros((len(st),)*2); nn = [(i, i+1) for i in range(L-1)]+([(L-1, 0)] if bc == "periodic" else [])
    for c, i in ix.items():
        H[i, i] = U/2*sum(x*(x-1) for x in c)+V*sum(c[a]*c[b] for a, b in nn)
        for a, b in nn+[(b, a) for a, b in nn]:
            if c[b] > 0 and c[a] < nmax: d = list(c); d[b] -= 1; d[a] += 1; H[ix[tuple(d)], i] -= t*math.sqrt(c[b]*(c[a]+1))
    w, v = np.linalg.eigh(H); return st, w, v

@check("V32-12", "own calculation: exact diagonalisation of the Bose-Hubbard chain; neutral_gap = second lowest minus lowest energy of the same particle number")
def _():
    from equipoise.boson import BoseHubbardChain
    rng = _rng(12); bad = []; out = []
    for _ in range(4):
        L = int(rng.integers(5, 7)); U = rng.uniform(6, 40); w = _bose(L, L, 3, 1., U, 0., "open")[1]; r = BoseHubbardChain(L, bc="open", n_max=3, n_bosons=L, t=1., U=U).exact_sector_ed()
        bad.append(not abs(r["neutral_gap"]/(w[1]-w[0])-1) < 1e-4); out.append(f"L=N={L}, U/t={U:.1f}: {r['neutral_gap']:.3f} (exact {w[1]-w[0]:.3f})")
    return not any(bad), f"{sum(bad)} of {len(bad)} wrong; " + "; ".join(out)

@check("V32-13", "analytic: ferromagnetic Ising chain with free ends, chi_zz = sum_ij tanh(K)^|i-j|; in units of the error bar, and the error bar itself must be small")
def _():
    from equipoise.metts import run_metts_thermodynamics
    from equipoise.lab import SpinModelSpec
    rng = _rng(13); N = 8; J = -rng.uniform(1.2, 1.5); T = 2.; K = -J/(4*KB*T); i = np.arange(N); ex = 6.02214076e23*(9.2740100783e-21)**2/1.602176634e-15*4/(4*KB*T)*(math.tanh(K)**abs(i[:, None]-i[None])).sum()/N; bad = []; out = []
    for seed in rng.integers(1, 10**6, 2):
        r = run_metts_thermodynamics(SpinModelSpec(family="heisenberg_xyz_chain", n_sites=N, boundary="open", Jx=0., Jy=0., Jz=J, metadata={"energy_unit": "meV"}), [T], n_samples=40, seed=int(seed), g_tensor=2*np.eye(3)); c, e = r.chi_kubo_tensor_emu_per_mol[0, 2, 2], r.chi_kubo_tensor_err_emu_per_mol[0, 2, 2]
        bad.append(not (abs(c-ex) < 5*e+.02*ex and e < .3*ex)); out.append(f"chi_zz {c:.3f} +- {e:.3f}, M_z {r.magnetization_per_site_muB[0, 2]:+.2f}")
    return not any(bad), f"{sum(bad)} of {len(bad)} wrong (exact {ex:.3f}, M_z 0); " + "; ".join(out)

@check("V32-14", "own calculation: exact diagonalisation (density-density order, energy at the requested particle number). Literature: hard-core bosons with V > 2 t at half filling are a charge-density wave (XXZ chain, Delta > 1). Analytic: ideal Bose gas on a ring with t < 0")
def _():
    from equipoise.boson import BoseHubbardChain, run_bose_hubbard_mps
    from equipoise.lab import run_experiment, QuantumLatticeModelSpec
    rng = _rng(14); V = rng.uniform(8, 30); r = BoseHubbardChain(10, bc="open", n_max=1, n_bosons=5, t=1., V=V).exact_sector_ed(); E = [_bose(10, N, 1, 1., 0., V, "open")[1][0] for N in (4, 5, 6)]; S = E[0]+E[2]-2*E[1]
    a = "superfluid" not in r["phase_diagnosis"]; out = [f"open chain V/t={V:.1f}, charge gap {S:.1f} t: label '{r['phase_diagnosis']}'"]
    U, mu = rng.uniform(1.5, 3), rng.uniform(30, 50); m = BoseHubbardChain(6, n_max=3, n_bosons=6, t=1., U=U, mu=mu); p = run_bose_hubbard_mps(m, chi_max=24, n_sweeps=6, n_trials=1); ex = _bose(6, 6, 3, 1., U, 0., "open")[1][0]-mu*6; b = abs(p["energy"]-ex) < 1e-3*abs(ex) and abs(p["n_bosons_expectation"]-6) < 1e-3; out.append(f"DMRG, 6 bosons, mu={mu:.0f}: <N>={p['n_bosons_expectation']:.2f}, E={p['energy']:.2f} (exact {ex:.2f})")
    q = run_experiment(QuantumLatticeModelSpec(family="bose_hubbard_1d", n_sites=5, bc_x="periodic", n_max=3, n_bosons=3, t=-1., U=0., V=0.), solver="ed", compute_gap=False); e = q["observables"]["energy_per_spin"]; ref = -6*math.cos(math.pi/5)/5; cc = [x for k, x in q["certificate"]["cross_checks"].items() if "bec" in k.lower() and isinstance(x, (int, float)) and not isinstance(x, bool) and "diff" not in k.lower()]
    c = abs(e-ref) < 1e-6 and all(min(abs(x-ref), abs(x-5*ref)) < 1e-6 for x in cc); out.append(f"ideal gas, t<0, ring of 5: energy per site {e:.4f} (analytic {ref:.4f}), reference in the certificate {cc}")
    return bool(a and b and c), "; ".join(out)

@check("V32-15", "own calculation: exact diagonalisation of random open Heisenberg chains (lowest energy of spin S+1 minus ground state). Definition: n_sites is used or refused; a residual against the bulk is the difference from the bulk value")
def _():
    from equipoise.disorder import run_disordered_spin_ensemble as run, simulate_disordered_nmr_and_stretched_t1 as nmr
    rng = _rng(15); bad = []; out = []
    s = [np.array([[0, .5], [.5, 0]]), np.array([[0, -.5j], [.5j, 0]]), np.diag([.5, -.5])]; op = lambda a, i, n: np.kron(np.kron(np.eye(2**i), a), np.eye(2**(n-1-i)))
    for n in (5, 6, 7):
        J = rng.uniform(.3, 1.5, n-1); H = sum(j*op(a, i, n)@op(a, i+1, n) for i, j in enumerate(J) for a in s); Sz = sum(op(s[2], i, n) for i in range(n)).diagonal().real; e0 = lambda m: np.linalg.eigvalsh(H[np.ix_(k := np.where(abs(Sz-m) < 1e-9)[0], k)])[0]; right = e0(n % 2/2+1)-e0(n % 2/2)
        r = run("1d_chain", n_sites=n, boundary="open", explicit_couplings_perp=list(J), n_samples=1, temperatures_K=[1.]); bad.append(not (abs(r.singlet_triplet_gap_mean_meV-right) < 1e-6 or not np.isfinite(r.singlet_triplet_gap_mean_meV))); out.append(f"{n} spins: gap {r.singlet_triplet_gap_mean_meV:.4f} (exact {right:.4f})")
    lat, ns = [("kagome_2d", 9), ("honeycomb_2d", 6), ("triangular_2d", 9)][rng.integers(3)]
    try: r = run(lat, n_sites=ns, n_samples=1, temperatures_K=[1.], retain_spectra_for_nmr=False); bad.append(not (r.n_sites == ns or any("n_sites" in w for w in r.warnings))); out.append(f"{lat} with n_sites={ns}: solved {r.n_sites} sites, no warning")
    except ValueError: bad.append(False)
    q = nmr(run("1d_chain", n_sites=5, boundary="open", n_samples=4, temperatures_K=[1., 20.], disorder_delta=.5), probe_geometry="bond_midpoint"); d = abs(q.exact_first_moment_shift_percent-q.bulk_predicted_shift_percent).max(); g = np.max(np.abs(q.first_moment_vs_bulk_sum_rule_residual_percent)); bad.append(not (abs(g-d) < 1e-6 or not np.isfinite(g))); out.append(f"first moment minus bulk {d:.3f} %, reported residual {g:.1e} %")
    return not any(bad), f"{sum(bad)} of {len(bad)} wrong; " + "; ".join(out)

@check("V32-16", "definition: the certified snapshot holds the numbers that the same call returned; a variational energy is not below the exact ground state")
def _():
    from equipoise.stm import Snapshot
    from equipoise.lab import run_experiment, QuantumLatticeModelSpec, SpinModelSpec
    from equipoise.metts import run_metts_thermodynamics
    U = _rng(16).uniform(1.5, 4); r = run_experiment(QuantumLatticeModelSpec(family="bose_hubbard_1d", n_sites=6, U=U, n_max=3), solver="mps", n_sweeps=4, n_trials=1, use_cpp=False); s = Snapshot(); e = r["observables"]["energy_per_spin"]; ex = _bose(6, int(r["observables"].get("n_bosons", 6)), 3, 1., U, 0., "open")[1][0]/6; a = abs(s.best_energy_per_spin-e) < 1e-6
    m = run_metts_thermodynamics(SpinModelSpec(family="heisenberg_xyz_chain", n_sites=4, boundary="open", Jx=1., Jy=1., Jz=1., metadata={"energy_unit": "meV"}), [8., 40., 120.], n_samples=6); z = Snapshot(); x, y = np.asarray(z.entropy_J_per_mol_K, float), np.asarray(m.entropy_J_per_mol_K, float); b = x.shape == y.shape and np.allclose(x, y, equal_nan=True) and np.isfinite(x).all()
    return bool(a and b), f"Bose-Hubbard U={U:.2f}: snapshot {s.best_energy_per_spin:.6f}, result {e:.6f} per site (exact {ex:.6f}); METTS entropy ({m.backend_used}): snapshot {np.round(x, 3).tolist()}, result {np.round(y, 3).tolist()}"
@check("V32-17", "analytic: a pi pulse on a line with matrix element m lasts 1 / (2 m Omega) (NV centre with 14N: m = sqrt 2); one pulse length for a whole frequency sweep")
def _():
    from equipoise import pulsed_odmr as po
    from equipoise.resonance import ODMRProbe
    rng = _rng(17); rab = rng.uniform(1, 2); probe = ODMRProbe.diamond_nv_minus(); Sx = probe.system.S0_ops[0]; B = (0, 0, rng.uniform(.002, .004)); w, v = np.linalg.eigh(probe.system.hamiltonian_MHz(b_ext_T=B)); M = abs(v.conj().T@Sx@v); L = sorted(w[j]-w[i] for i in range(9) for j in range(9) if w[j]-w[i] > 2880 and M[j, i] > .5); right = 1/(2*math.sqrt(2)*rab); bad = []; out = []
    for f in L[1:3]: r = probe.run_pulse_protocol(po.build_pulsed_odmr_protocol([f], mw_rabi_MHz=rab), b_ext_T=B); bad.append(not abs(r["pi_us"]/right-1) < .03); out.append(f"line {f:.2f} MHz: pi pulse {r['pi_us']:.4g} us (right {right:.4f}), contrast {r['contrast'][0]:.3f}")
    r = probe.run_pulse_protocol(po.build_hahn_echo_protocol([1.], mw_freq_MHz=L[2], mw_rabi_MHz=10., optical_readout=False), b_ext_T=B); bad.append(not abs(r["pi_us"]*20*math.sqrt(2)-1) < .03); out.append(f"Hahn echo: pi pulse {r['pi_us']:.4g} us (right {1/(20*math.sqrt(2)):.4f})")
    return not any(bad), f"{sum(bad)} of {len(bad)} wrong; " + "; ".join(out)

@check("V32-18", "independent implementation: the CW spectrum of the same optical cycle on a window that holds the lines, and its own ground-state populations")
def _():
    from equipoise.open_system import OpticalCycleModel
    from equipoise.odmr_uncertainty import evaluate_odmr_parameter_uncertainty as ev
    rng = _rng(18); c = OpticalCycleModel.nv_minus_preset(host_nitrogen=None); bad = []; out = []
    for b in (rng.uniform(.002, .003), rng.uniform(.004, .006)):
        d = c.cw_spectrum(np.linspace(2870-28.03e3*b-20, 2870+28.03e3*b+20, 601), b_ext_T=(0, 0, b), laser_rate_per_us=1.5, mw_rabi_MHz=2.); r = ev("nv_minus", {"isc_upper_ms1_per_us": {"kind": "uniform", "min": 79.9, "max": 80.1}}, b_ext_T=(0, 0, b), n_samples=4); n = r["nominal_evaluation"]
        pop = float(np.asarray(d["ground_ms_populations"])[[abs(float(str(m).split("=")[-1])) < .1 for m in d["ground_ms_labels"]]][0]); q = r["distribution_summary"]["quantiles"]["ms0_population"]["q50"]
        bad.append(not (abs(n["peak_contrast"]/max(d["contrast"])-1) < .1 and not r["candidate_excluded_under_range"] and abs(q-pop) < .05)); out.append(f"{b*1e3:.1f} mT: contrast {n['peak_contrast']:.4f} (own spectrum {max(d['contrast']):.4f}), excluded {r['candidate_excluded_under_range']}, m_s=0 population {q:.3f} (own {pop:.3f})")
    return not any(bad), f"{sum(bad)} of {len(bad)} wrong; " + "; ".join(out)

@check("V32-19", "definition (docstring): the evaluation without uncertainties reproduces cw_spectrum of the cycle that was passed in")
def _():
    from equipoise.open_system import OpticalCycleModel, ElectronicManifold as M
    from equipoise.odmr_uncertainty import evaluate_odmr_parameter_uncertainty as ev
    rng = _rng(19); bad = []; out = []; b0 = OpticalCycleModel.nv_minus_preset(host_nitrogen=None); g = rng.uniform(.8, 1.6)
    s = OpticalCycleModel(manifolds=[M(name="g", spin=1.5, zfs_D_GHz=.035, role="ground"), M(name="e", spin=1.5, zfs_D_GHz=.2, role="excited"), M(name="m", spin=0., role="metastable")], transitions=[{"from": "g", "to": "e", "kind": "optical_pump", "spin_conserving": True}, {"from": "e", "to": "g", "kind": "radiative", "rate_per_us": 100., "spin_conserving": True}, {"from": "e", "to": "m", "kind": "isc", "rates_by_ms": {1.5: 60., .5: 10., -.5: 10., -1.5: 60.}}, {"from": "m", "to": "g", "kind": "isc", "rates_by_ms": {1.5: 1., .5: 4., -.5: 4., -1.5: 1.}}], relaxation={"t1_rate_per_us": 2e-4, "dephasing_rate_per_us": g})
    ax = np.ones(3)/3**.5; ex = np.array([-1, -1, 2])/6**.5
    for nm, c, f, b in (("NV preset", b0, np.linspace(2840, 2900, 61), (0, 0, 0)), ("S = 3/2 cycle", s, np.linspace(40, 100, 61), (0, 0, 0)), ("NV rotated to [111]", b0.rotated(np.column_stack([ex, np.cross(ax, ex), ax])), np.linspace(2800, 2940, 141), tuple(1e-3*ax)), ("NV, dephasing key gamma_phi_per_us", OpticalCycleModel(manifolds=list(b0.manifolds), transitions=b0.transitions_cfg, relaxation={"gamma_1_per_us": 2e-4, "gamma_phi_per_us": .1*g}, temperature_K=300.), np.linspace(2840, 2900, 61), (0, 0, 0))):
        d = c.cw_spectrum(f, b_ext_T=b, laser_rate_per_us=1.5, mw_rabi_MHz=2.); n = ev(c, freqs_MHz=f, b_ext_T=b)["nominal_evaluation"]; C = np.max(np.abs(d["contrast"])); bad.append(not abs(n["peak_contrast"]/C-1) < .01); out.append(f"{nm}: contrast {n['peak_contrast']:.4f} (cw_spectrum {C:.4f})")
    return not any(bad), f"{sum(bad)} of {len(bad)} wrong; " + "; ".join(out)

@check("V32-20", "analytic: shot-noise limit of a Ramsey fringe S = R (1 - C (1 - e^(-tau/T2*) cos(phi)) / 2) at tau = T2* and mid-fringe")
def _():
    from equipoise import pulsed_odmr as po
    rng = _rng(20); T, C, R, g = rng.uniform(1, 10), rng.uniform(.02, .3), 10**rng.uniform(4, 6), rng.uniform(1.99, 2.01); gam = 2*math.pi*g*MUB/4.135667696e-6   # rad / (us T): meV / (h in meV us)
    r = po.compute_odmr_sensitivity(coherence_time_us=T, contrast=C, count_rate_cps=R, g_eff=g, profile="ramsey")["eta_nT_per_sqrt_Hz"]; slope = C/2*math.exp(-1)*T*gam; right = 1e9*math.sqrt((1-C/2)/R)/slope
    return bool(abs(r/right-1) < .15), f"T2*={T:.1f} us, contrast {C:.2f}, {R:.2g} counts/s: {r:.3f} nT/sqrt(Hz) (right {right:.3f})"

@check("V32-21", "self-consistency: peak heights on the default frequency grid against a grid of 2 kHz; area against the sum of the line weights")
def _():
    from equipoise import p1_bath as pb
    B = _rng(21).uniform(.2, .35); kw = dict(method="enumerate", host_nitrogen=None, crossing_window_MHz=5., n_configurations=0, exact_pair_radius_nm=0., min_distance_nm=.5); r = pb.simulate_nv_p1_static_spectrum(1., (0, 0, B), **kw); f, y = r["freqs_MHz"], r["line_strength"]; br = r["bare_transitions"]; f0, w = np.asarray(br["freq_MHz"]), np.asarray(br["weight"]); top = np.unique(np.round(f0[w > .5*w.max()], 3))
    fine = np.concatenate([np.linspace(c-.6, c+.6, 601) for c in top]); pk = pb.simulate_nv_p1_static_spectrum(1., (0, 0, B), freqs_MHz=fine, **kw)["line_strength"].reshape(len(top), -1).max(1); got = np.array([y[abs(f-c) < .6].max() if (abs(f-c) < .6).any() else 0 for c in top]); area = np.trapezoid(y, f)/w.sum()
    return bool((got/pk).min() > .9 and abs(area-1) < .1), f"{B:.2f} T, step {np.diff(f).max():.3f} MHz: peaks {np.round(got/pk, 2).tolist()} of the right height, area {area:.2f} (right 1)"

@check("V32-22", "own calculation: derivative of the fitted superposition Hamiltonian by a small central difference; the result must not depend on the unit of the displacements")
def _():
    from equipoise import cef_superposition as cs
    rng = _rng(22); a = 2.4; pos = [a*np.array(v, float) for v in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, rng.uniform(.88, .95)), (0, 0, -1))]; J = 3.5; fit = cs.fit_superposition_cef(cs.superposition_cef_hamiltonian(J, pos, {2: 1., 4: .01, 6: 1e-4}, r0_A=a), pos, J, r0_A=a); L = [(i+1, r) for i, r in enumerate(pos)]
    u = np.zeros((7, 3, 3)); u[0] = .2*np.eye(3); u[1:] = -.1*np.eye(3); bad = []; out = []
    for unit in (1., 1e-4):
        D = cs.stark_operators_from_displacements(fit, L, u*unit, 0)[2]/unit; f = lambda x: fit.hamiltonian([r+(u[k, :, 2]-u[0, :, 2])*x for k, r in L]); d = (f(1e-6)-f(-1e-6))/2e-6; d = d-np.trace(d)/8*np.eye(8); q = np.linalg.norm(D)/np.linalg.norm(d); bad.append(not abs(q-1) < .01); out.append(f"displacements in units of {unit:g}: norm {q:.3f} of the derivative")
    return not any(bad), f"{sum(bad)} of {len(bad)} wrong; " + "; ".join(out)
def _gvec(lat, n):
    m = np.arange(-n, n+1); m = np.stack(np.meshgrid(m, m, m, indexing="ij"), -1).reshape(-1, 3); return m[np.any(m != 0, 1)]@(2*np.pi*np.linalg.inv(lat).T)

@check("V32-23", "analytic: Gaussian charge in a periodic dielectric, E(isolated) - E(periodic) from its own reciprocal sum; the potential handed over is the exact one of that charge. The result must not depend on the width of the model charge")
def _():
    import equipoise as eq
    rng = _rng(23); K = 14.39964547842567; bad = []; out = []; q = int(rng.choice([1, -1, 2])); s = rng.uniform(1.1, 1.4); eps = rng.uniform(5, 10); lat = np.array([[12., 0, 0], [-6, 12*.75**.5, 0], [0, 0, 11.]])*rng.uniform(.95, 1.1); g = _gvec(lat, 12); g2 = (g*g).sum(1); vol = abs(np.linalg.det(lat))
    right = K*q*q/(2*math.sqrt(np.pi)*s*eps)-2*np.pi*K*q*q/(eps*vol)*np.sum(np.exp(-s*s*g2)/g2); pts = rng.random((60, 3))@lat; v = np.cos(pts@g.T)@(4*np.pi*K*q/(eps*vol)*np.exp(-s*s*g2/2)/g2)
    for w in (.7, 1., 1.6): r = eq.compute_fnv_charge_correction(lat, q, eps, gaussian_width_A=w, defect_potential=v, bulk_potential=0*v, sample_positions_cart_A=pts, potential_unit="V", alignment_cutoff_radius_A=5.)["total_correction_eV"]; bad.append(not abs(r/right-1) < .01); out.append(f"width {w}: {r:.4f}")
    return not any(bad), f"charge {q:+d}: right {right:.4f} eV; " + "; ".join(out)

@check("V32-24", "analytic: spin-spin zero-field splitting; doubly occupied orbitals cancel, so all occupied orbitals (up and down) give the same D as the unpaired ones alone; own two-body sum for a pair of distant orbitals: D = -(3/2) (mu_0/4 pi) (g mu_B)^2 / (h R^3)")
def _():
    import equipoise as eq
    rng = _rng(24); L, n = 13., 36; x = (np.arange(n)/n-.5)*L; r = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1); lat = np.eye(3)*L; g = lambda s, c=(0, 0, 0): np.exp(-((r-np.array(c))**2).sum(-1)/(2*s*s)); a = rng.uniform(.7, .8); un = [r[..., 0]*g(a), r[..., 1]*g(a)]; core = [g(.7), g(.7, rng.uniform(-1, 1, 3))]
    u = eq.compute_spin_dipolar_zfs_from_orbitals(lat, un); b = eq.compute_spin_dipolar_zfs_from_orbitals(lat, core+un, core); return bool(abs(b.D_MHz/u.D_MHz-1) < .02 and abs(b.E_MHz-u.E_MHz) < .02*abs(u.D_MHz)), f"D, E = {u.D_MHz:.0f}, {u.E_MHz:.0f} MHz (unpaired orbitals), {b.D_MHz:.0f}, {b.E_MHz:.0f} MHz (all orbitals; their non-orthogonality to the unpaired ones is removed by the code)"

@check("V32-25", "definition: a wave-function file with doubly occupied bands and no list of unpaired bands is refused (or gives the D of the unpaired bands); a cell in the file that differs from the candidate's cell is not replaced silently")
def _():
    import struct
    import equipoise as eq
    rng = _rng(25); cand = eq.enumerate_defect_candidates("diamond", supercell=(2, 2, 2), pair_complexes=[{"host_element_1": "C", "defect_1": "N", "host_element_2": "C", "defect_2": "vacancy", "max_distance_A": 1.7}])[0]; lat = np.asarray(cand.defect_supercell.lattice_vectors_angstrom); n = 24; f = np.stack(np.meshgrid(*[np.arange(n)/n]*3, indexing="ij"), -1)
    def orb(c, s, k=None): d = f-np.asarray(c); d -= np.round(d); r = d@lat; g = np.exp(-(r*r).sum(-1)/(2*s*s)); return g if k is None else g*r[..., k]
    bands = [orb(c, .7) for c in rng.uniform(.1, .9, (3, 3))]+[orb((.5, .5, .5), .75, k) for k in (0, 1)]; fr = np.round(np.fft.fftfreq(n)*n).astype(int); mi = np.stack(np.meshgrid(fr, fr, fr, indexing="ij"), -1).reshape(-1, 3); sel = np.all(abs(mi) < n//2, 1); rec = lambda b: struct.pack("<I", len(b))+b+struct.pack("<I", len(b)); ig = int(sel.sum())
    def blob(la, bs): return b"".join([rec(struct.pack("<i3diid", 1, 0., 0., 0., 1, 0, 1.)), rec(struct.pack("<4i", ig, ig, 1, len(bs))), rec((2*np.pi*np.linalg.inv(la/.529177210903).T).astype("<f8").tobytes()), rec(mi[sel].astype("<i4").tobytes())]+[rec(np.fft.fftn(b).reshape(-1)[sel].astype("<c16").tobytes()) for b in bs])
    right = eq.compute_spin_dipolar_zfs_from_orbitals(lat, bands[3:]).D_MHz; bad = []; out = []
    for nm, b, kw, ref in (("all bands", blob(lat, bands), {}, right), ("cell 1.5 times larger", blob(1.5*lat, bands[3:]), dict(unpaired_band_indices=(0, 1)), eq.compute_spin_dipolar_zfs_from_orbitals(1.5*lat, bands[3:]).D_MHz)):
        try: D = eq.ingest_defect_dft_results(cand, ground_spin=1., qe_wfc_ground=b, **kw).ground_zfs.D_MHz; bad.append(not abs(D/ref-1) < .02); out.append(f"{nm}: D = {D:.0f} MHz (right {ref:.0f})")
        except ValueError as e: bad.append(False); out.append(f"{nm}: refused")
    return not any(bad), "; ".join(out)

@check("V32-26", "literature: NV centre in diamond, 3A2 - 3E is allowed whatever the order in which the manifolds are given. Analytic (Wigner-Eckart): intersystem crossing of S = 3/2 to a doublet by one component of the orbital moment differs between |m_s| = 1/2 and 3/2 in C2v, Cs, C2h, Ci")
def _():
    from equipoise.defect_screening import screen_defect_symmetry as f
    rng = _rng(26); bad = []; out = []
    for pg, man in [("C3v", ["3A2", "1E", "1A1", "3E"]), ("C2v", ["4A2", "4B1", "2A1"]), ("Cs", ["4A\"", "4A'", "2A'"]), ("Ci", ["4Ag", "4Au", "2Au"])]:
        if pg == "C3v": man = [man[i] for i in (0, *(1+rng.permutation(3)))]
        r = f(pg, man); bad.append(r["verdict"] == "excluded"); out.append(f"{pg} {' '.join(man)}: {r['verdict']}")
    return not any(bad), f"{sum(bad)} of {len(bad)} wrong; " + "; ".join(out)
def _true_group(uc, c, d, l1, l2, hexa):
    """Point group of a pair (labels l1, l2 at c -+ d/2) in a host crystal: own search over the operations of the holohedry."""
    import itertools
    L = np.asarray(uc.lattice_vectors_angstrom); P, E = [], []; c0 = np.floor(np.linalg.solve(L.T, c)).astype(int); n = np.ceil(7/abs(1/np.linalg.norm(np.linalg.inv(L), axis=0))).astype(int)+2
    for t in itertools.product(*[range(-k, k+1) for k in n]):
        for s in uc.sites:
            r = (np.asarray(s.frac_coords)+t+c0)@L-c
            if np.linalg.norm(r) < 6.5: P.append(r); E.append(s.element)
    P, E = np.array(P), np.array(E); inner = np.linalg.norm(P, axis=1) < 6.3; rot = lambda a: np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.]])
    ops = [rot(np.pi*k/3)@np.diag([1., m, 1])@np.diag([1., 1, h]) for k in range(6) for m in (1, -1) for h in (1, -1)] if hexa else [np.diag(s)@np.eye(3)[list(p)] for p in itertools.permutations(range(3)) for s in itertools.product((1., -1), repeat=3)]; g = []
    for R in ops:
        b = R@d/2
        if np.allclose(b, d/2, atol=.02) or (np.allclose(b, -d/2, atol=.02) and l1 == l2):
            D = np.linalg.norm((P[inner]@R.T)[:, None]-P[None], axis=2)
            if D.min(1).max() < .06 and np.all(E[D.argmin(1)] == E[inner]): g.append((round(np.linalg.det(R)), round(np.trace(R))))
    return {(1, 0, 0, 0): "C1", (2, 1, 0, 0): "Ci", (2, 0, 1, 0): "C2", (2, 0, 0, 1): "Cs", (3, 0, 0, 0): "C3", (4, 1, 1, 1): "C2h", (4, 0, 1, 2): "C2v", (6, 0, 0, 3): "C3v", (12, 1, 3, 3): "D3d", (12, 0, 3, 4): "D3h"}.get((len(g), g.count((-1, -3)), g.count((1, -1)), g.count((-1, 1))), str(len(g)))

@check("V32-27", "own calculation: point group of a pair of defects by a search over all operations of the host around the centre of the pair; pairs of two different defects on inequivalent sites are both listed (N on h, vacancy on k, and the reverse)")
def _():
    import equipoise as eq
    from equipoise.substitutional_lattice import resolve_crystal_structure
    rng = _rng(27); bad = []; out = []
    for host, hexa, sc, p in (("diamond", False, (3, 3, 3), ("C", "vacancy", "C", "vacancy", 2.6)), ("hbn", True, (5, 5, 2), [("B", "C", "B", "vacancy", 2.6), ("B", "vacancy", "N", "vacancy", 3.4)][rng.integers(2)])):
        uc = resolve_crystal_structure(host)
        for x in eq.enumerate_defect_candidates(host, supercell=sc, pair_complexes=[dict(zip(("host_element_1", "defect_1", "host_element_2", "defect_2", "max_distance_A"), p))]):
            d = np.asarray(x.primary_axis_cart)*x.pair_distance_A; c = np.asarray(x.defect_center_cart_A); t = _true_group(uc, c, d, (p[0], p[1]), (p[2], p[3]), hexa); bad.append(x.candidate_point_group != t)
            if bad[-1]: out.append(f"{x.formula_label} at {x.pair_distance_A:.2f} A: {x.candidate_point_group} (right {t})")
    cs = eq.enumerate_defect_candidates("4h-sic", supercell=(4, 4, 1), pair_complexes=[{"host_element_1": "C", "defect_1": "N", "host_element_2": "C", "defect_2": "vacancy", "max_distance_A": 3.12}]); uc = resolve_crystal_structure("4h-sic"); lat = np.asarray(uc.lattice_vectors_angstrom); C = np.array([s.frac_coords for s in uc.sites if s.element == "C"])@lat; Si = np.array([s.frac_coords for s in uc.sites if s.element == "Si"])@lat
    im = np.array([[i, j, k] for i in range(-3, 4) for j in range(-3, 4) for k in range(-2, 3)])@lat
    def env(r): d = np.sort(np.linalg.norm((Si[None]+im[:, None]).reshape(-1, 3)-r, axis=1)); return tuple(np.round(d[:9], 1))
    kinds = {(env(np.asarray(x.added_impurity_sites[0]["cart_coords_angstrom"])@np.eye(3)), env(np.asarray(x.removed_host_sites[0]["cart_coords_angstrom"]))) for x in cs}; mixed = {k for k in kinds if k[0] != k[1]}; rev = all((b, a) in mixed for a, b in mixed) and len(mixed) > 0; bad.append(not rev); out.append(f"4H-SiC N-V pairs: {len(mixed)} of 2 mixed (h, k) arrangements listed")
    return not any(bad), f"{sum(bad)} of {len(bad)} wrong; " + "; ".join(out)

@check("V32-28", "analytic: a compensated donor and acceptor of equal concentration put the Fermi level at (E_D + E_A)/2 + kT (ln g_D - ln g_A)/2; with donors alone and no carriers there is no root (a ValueError)")
def _():
    from equipoise.charge_neutrality import ChargeStateDefect as C, solve_charge_neutrality as f
    rng = _rng(28); bad = []; out = []; ed, ea = rng.uniform(3.6, 4.), rng.uniform(1.8, 2.2); D = C.from_transition_levels("D", 1e18, {(1, 0): ed}, degeneracy={0: 2}); A = C.from_transition_levels("A", 1e18, {(0, -1): ea}, degeneracy={0: 2})
    for T in (300., 200., 100.): kt = 8.617333262e-5*T; right = (ed+ea)/2+kt*(math.log(1/2)+math.log(2/1))/2; r = f([D, A], band_gap_eV=5.47, temperature_K=T)["fermi_level_eV"]; bad.append(not abs(r-right) < 1e-3); out.append(f"{T:.0f} K: {r:.4f} eV (right {right:.4f})")
    try: r = f([D], band_gap_eV=5.47, temperature_K=300.)["fermi_level_eV"]; bad.append(True); out.append(f"donors alone: {r:.3f} eV (no solution exists)")
    except ValueError: bad.append(False)
    return not any(bad), f"{sum(bad)} of {len(bad)} wrong; " + "; ".join(out)

@check("V32-29", "analytic: point dipoles for the spin-spin D of two distant orbitals in a hexagonal cell. Own calculation: anisotropic Ewald sum of a point charge. Definition: units written next to E; the space group of CsCl has 48 operations per primitive cell")
def _():
    import equipoise as eq
    from equipoise.defect_candidates import discover_space_group_operations as ops
    from equipoise.abinitio import CrystalSite, CrystalStructure
    rng = _rng(29); out = []; ok = []; a = rng.uniform(9.5, 10.5); lat = np.array([[a, 0, 0], [-a/2, a*.75**.5, 0], [0, 0, a]]); n = 40; r = (np.stack(np.meshgrid(*[np.arange(n)/n]*3, indexing="ij"), -1)-.5)@lat; s = .465*a; o = [np.exp(-((r-np.array([x*s/2, 0, 0]))**2).sum(-1)/(2*.45**2)) for x in (1, -1)]; D = eq.compute_spin_dipolar_zfs_from_orbitals(lat, o).D_MHz; ref = -1.5*52041.016/s**3; ok.append(abs(D/ref-1) < .1); out.append(f"two orbitals {s:.1f} A apart: D = {D:.0f} MHz (point dipoles {ref:.0f})")
    K = 14.39964547842567; la = np.diag([9., 9., rng.uniform(16, 20)]); ep = np.diag([rng.uniform(12, 15), 0, rng.uniform(3, 4)]); ep[1, 1] = ep[0, 0]; g = _gvec(la, 16); geg = np.einsum("ni,ij,nj->n", g, ep, g); m = g@la.T/(2*np.pi)@la; d = np.sqrt(np.einsum("ni,ij,nj->n", m, np.linalg.inv(ep), m)); de, vol, et = np.linalg.det(ep), abs(np.linalg.det(la)), .9; v = sum(math.erfc(et*x)/x for x in d[et*d < 6])/math.sqrt(de)+4*np.pi/vol*np.sum(np.exp(-geg/4/et**2)/geg)-2*et/math.sqrt(np.pi*de)-np.pi/vol/et**2; c = [eq.compute_fnv_charge_correction(la, 1, ep, gaussian_width_A=w)["total_correction_eV"] for w in (.6, 1.)]; ok.append(all(abs(x+K*v/2) < .002 for x in c)); out.append(f"point charge, anisotropic dielectric: {c[0]:.4f}, {c[1]:.4f} eV for two model widths (right {-K*v/2:.4f})")
    z = [eq.parse_pyzfs_output(t) for t in ("D = 2.87 GHz\nE = 5.0 MHz\n", {"D_GHz": 2.87, "E_MHz": 5., "source": "x"})]; ok.append(all(abs(x.D_MHz-2870) < 1e-6 and abs(x.E_MHz-5) < 1e-6 for x in z)); out.append(f"E = 5 MHz read as {[round(x.E_MHz, 3) for x in z]} MHz")
    n = [len(ops(CrystalStructure(L, [CrystalSite(index=i, label=e, element=e, frac_coords=tuple((np.array(p)@np.linalg.inv(L)) % 1.), cart_coords_angstrom=tuple(p)) for i, (e, p) in enumerate([("Cs", (0., 0, 0)), ("Cl", (2.06,)*3)])]))) for L in (np.eye(3)*4.12, np.array([[1., 0, 0], [0, 1, 0], [1, 1, 1]])*4.12)]; ok.append(n == [48, 48]); out.append(f"CsCl: {n[0]} and {n[1]} operations for two choices of the cell")
    return all(ok), "; ".join(out)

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
