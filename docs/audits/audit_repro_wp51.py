#!/usr/bin/env python3
"""Acceptance checks V29-1 to V29-17 (work package WP51, see AUDIT_HANDOFF_WP51.md), written against main b8c27c7 and 2fd3b75
(spin_crossover, vdw_magnetism and spin_orbit_pairing as added in 28432f3).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp51.py [ID ...]
References: own calculations written for this file (grand potential of a BdG matrix, magnon sums on graded meshes, the full 3d^n matrix in a field), closed formulas, definitions.
AUDIT_SEED=<integer> (default 29) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the check with at least three seeds. Do not tune the code or this file to make a check pass.
"""
import math, os, sys, time, warnings
import numpy as np
SEED = int(os.environ.get("AUDIT_SEED", "29"))
CHECKS = []
KB, MUB = 8.617333262145e-2, 5.7883817982e-2   # meV/K, meV/T
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco
def _rng(k): return np.random.default_rng([SEED, 2900+k])
S0, SX, SY, SZ = np.eye(2), np.array([[0, 1.], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1., -1])
ISY = np.array([[0, 1.], [-1, 0]])
def fd(x): return .5*(1-np.tanh(np.clip(x, -700, 700)/2))

def _wannier(R, h, sites=None):
    from equipoise.abinitio import WannierTightBinding
    n = len(h[0]); return WannierTightBinding(num_wann=n, r_vectors=np.array(R), ndegen=np.ones(len(R), int), h_r_meV=np.array(h, complex), orbital_site_indices=list(range(n)) if sites is None else sites, orbital_labels=[f"o{i}" for i in range(n)])
def _band(tx, ty, tp):
    """one orbital per cell on a square lattice"""
    R = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (1, 1, 0), (-1, -1, 0), (1, -1, 0), (-1, 1, 0)]
    return _wannier(R, [[[x]] for x in (0, -tx, -tx, -ty, -ty, -tp, -tp, -tp, -tp)])
def _hk(kx, ky, tx, ty, tp, mu, soc=0., kind="", h=(0, 0, 0)):
    """own 2 x 2 Hamiltonian at wave numbers kx, ky (radian): hopping, Ising (along x) or Rashba coupling, Zeeman energy -h.sigma"""
    e = -2*tx*np.cos(kx)-2*ty*np.cos(ky)-4*tp*np.cos(kx)*np.cos(ky)-mu
    g = {"ising": (0*kx, 0*kx, soc*np.sin(kx)), "rashba": (soc*np.sin(ky), -soc*np.sin(kx), 0*kx), "": (0*kx,)*3}[kind]
    return e[..., None, None]*S0+sum((g[i]-h[i])[..., None, None]*s for i, s in enumerate((SX, SY, SZ)))
def _pair_chi(H, Hm, kT, d=.02):
    """own: minus the curvature of the grand potential per site in a small singlet gap Delta (i sigma_y); d in units of kT"""
    def om(D):
        B = np.zeros(H.shape[:-2]+(4, 4), complex); B[..., :2, :2] = H; B[..., 2:, 2:] = -np.swapaxes(Hm, -1, -2); B[..., :2, 2:] = D*ISY; B[..., 2:, :2] = D*ISY.T
        x = np.abs(np.linalg.eigvalsh(B))/2/kT; return -kT/2*np.mean(np.sum(x+np.log1p(np.exp(-2*x)), -1))
    D = d*kT; return -(om(D)-om(0.))/D**2

@check("V29-1", "own calculation: second derivative of the BdG grand potential in the pair amplitude, same instability condition, one band with and without spin-orbit coupling, field in the plane and along z; definition: without spin-orbit coupling the critical field does not depend on the direction of the field")
def _():
    from equipoise.spin_orbit_pairing import SpinorTightBinding as T, compute_ising_pauli_critical_field as f
    rng = _rng(1); n = 48; k = 2*np.pi*np.arange(n)/n; kx, ky = np.meshgrid(k, k, indexing="ij"); bad = []; worst = 0.; N = 0
    for kind in ("", "ising", "rashba"):
        tx, ty, tp = rng.uniform(80, 110), rng.uniform(80, 110), rng.uniform(-25, 25); mu = rng.uniform(-150, 20); so = rng.uniform(40, 90) if kind else 0.; Tc = rng.uniform(32, 42); Te = Tc*rng.uniform(.6, .75)
        s = T.from_spinless_wannier(_band(tx, ty, tp), **({kind+"_soc": so} if kind else {})); a = (tx, ty, tp, mu, so, kind); chi = lambda h, kT: _pair_chi(_hk(kx, ky, *a, h), _hk(-kx, -ky, *a, h), kT); c0 = chi((0, 0, 0), Tc)
        for i, d in enumerate(np.eye(3)):
            if i == (0 if kind == "rashba" else 1): continue
            lo, hi = 0., 4*Tc
            while chi(hi*d, Te) > c0: lo, hi = hi, 2*hi
            for _ in range(22):
                m = (lo+hi)/2
                if chi(m*d, Te) > c0: lo = m
                else: hi = m
            with warnings.catch_warnings(): warnings.simplefilter("ignore"); c = f(s, kT_c0=Tc, kT_eval=Te, mu=mu, nk=n, field_direction=d)["zeeman_hc2_meV"]
            r = abs(c/lo-1); worst = max(worst, r); N += 1
            if not r < 5e-3: bad.append(f"{kind or 'no'} spin-orbit coupling, field {'xyz'[i]}: {c:.2f} meV instead of {lo:.2f}")
    return not bad, f"{len(bad)} of {N} critical fields wrong, largest deviation {100*worst:.1f} %" + (f"; e.g. {'; '.join(bad[:3])}" if bad else "")

@check("V29-2", "own calculation: the textbook gap equation of a one-band singlet superconductor in a Zeeman field on a mesh of 1024 x 1024. The value with the default mesh agrees to 5 %, or the function says that the mesh is too coarse (warning, or converged = False)")
def _():
    from equipoise.spin_orbit_pairing import SpinorTightBinding as T, compute_ising_pauli_critical_field as f
    rng = _rng(2); n = 1024; k = 2*np.pi*(np.arange(n//2)+.5)/n; bad = []; out = []
    for j in range(3):
        t, mu, Tc = rng.uniform(90, 110), rng.uniform(-90, -30), rng.uniform(4., 7.); Te = .25*Tc; e = (-2*t*(np.cos(k)[:, None]+np.cos(k)[None])-mu).ravel()
        def chi(h, kT): return np.mean((np.tanh((e+h)/2/kT)+np.tanh((e-h)/2/kT))/4/e)
        c0 = chi(0., Tc); lo, hi = 0., 4*Tc
        for _ in range(16):
            m = (lo+hi)/2
            if chi(m, Te) > c0: lo = m
            else: hi = m
        with warnings.catch_warnings(record=True) as w: warnings.simplefilter("always"); r = f(T.from_spinless_wannier(_band(t, t, 0.)), kT_c0=Tc, kT_eval=Te, mu=mu, field_direction=(0, 0, 1))
        told = bool(w) or bool(r.get("warnings")) or any("converged" in key and not bool(v) for key, v in r.items()); out.append(f"{r['zeeman_hc2_meV']:.2f} (own {lo:.2f}{', told' if told else ''})")
        if not (told or abs(r["zeeman_hc2_meV"]/lo-1) < .05): bad.append(j)
    return not bad, f"{len(bad)} of 3 wrong without a word; critical Zeeman energies in meV: {', '.join(out)}"

def _dense_lambda(tx, ty, tp, mu, U, kT, n):
    """own: singlet and triplet pairing eigenvalues of the one-band Hubbard model in RPA (textbook vertices, full mesh)"""
    k = 2*np.pi*np.arange(n)/n; e = (-2*tx*np.cos(k)[:, None]-2*ty*np.cos(k)[None]-4*tp*np.cos(k)[:, None]*np.cos(k)[None]-mu); fe = fd(e/kT); X = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            q = np.roll(e, (-a, -b), (0, 1)); d = e-q; s = abs(d) < 1e-7; X[a, b] = np.mean(np.where(s, fe*(1-fe)/kT, -(fe-fd(q/kT))/np.where(s, 1, d)))
    cs, cc = X/(1-U*X), X/(1+U*X); K = (np.tanh(e/2/kT)/2/np.where(abs(e) < 1e-9, 1e-9, e)).ravel(); i = np.arange(n*n); x, y = i//n, i % n; dm = lambda V, s: V[(x[:, None]-s*x[None]) % n, (y[:, None]-s*y[None]) % n]; res = []
    for sg, V in ((1, U+1.5*U*U*cs-.5*U*U*cc), (-1, -.5*U*U*cs-.5*U*U*cc)):
        M = (dm(V, 1)+sg*dm(V, -1))/2; M = -np.sqrt(K)[:, None]*M*np.sqrt(K)[None]/n/n; res.append(np.sort(np.linalg.eigvalsh((M+M.T)/2))[::-1])
    return res, (U*X).max()

@check("V29-3", "own calculations: attraction U times the own pair susceptibility (second derivative of the BdG grand potential; the gap of run_spinful_nambu_bdg opens where it is 1); textbook singlet and triplet RPA vertices of the Hubbard model without spin-orbit coupling. The largest eigenvalue is 1 at the transition")
def _():
    from equipoise.spin_orbit_pairing import SpinorTightBinding as T, compute_spinful_pauli_rpa as rpa, solve_spin_orbit_pairing_gap as gap, run_spinful_nambu_bdg as bdg
    from equipoise.fluctuation_pairing import hubbard_kernel
    rng = _rng(3); n = 8; k = 2*np.pi*np.arange(n)/n; kx, ky = np.meshgrid(k, k, indexing="ij"); out = []; ok = True
    for kind in ("", "ising", "rashba"):
        tx, ty, tp, mu, kT = rng.uniform(80, 110), rng.uniform(80, 110), rng.uniform(-25, 25), rng.uniform(-150, 20), rng.uniform(9, 20); so = rng.uniform(30, 80) if kind else 0.; a = (tx, ty, tp, mu, so, kind); s = T.from_spinless_wannier(_band(tx, ty, tp), **({kind+"_soc": so} if kind else {}))
        c = _pair_chi(_hk(kx, ky, *a), _hk(-kx, -ky, *a), kT, .01); r = rpa(s, hubbard_kernel([0], U=1e-6), nk=n, kT=kT, mu=mu); g = lambda x: bdg(s, pairing_u_attr_meV=x/c, nk=n, kT=kT, mu=mu, max_iter=4000, tol=1e-10).max_gap_meV
        lam = float(gap(s, r, hubbard_kernel([0], U=-1/c), n_eig=1, include_rpa_fluctuation=False).eigenvalues[0]); ctrl = g(1.03) > .3 and g(.97) < 1e-3; ok &= ctrl and abs(lam-1) < 1e-3; out.append(f"{lam:.4f}")
    tx, ty, tp, mu, kT = 100., 95., -20., rng.uniform(-60, 0), 20.; U = 100.; o, a1 = _dense_lambda(tx, ty, tp, mu, U, kT, 6); U *= .8/a1; o, _a = _dense_lambda(tx, ty, tp, mu, U, kT, 6)
    s = T.from_spinless_wannier(_band(tx, ty, tp)); K = hubbard_kernel([0], U=U); c = gap(s, rpa(s, K, nk=6, kT=kT, mu=mu), K, n_eig=1).eigenvalues[0]; top = max(o[0][0], o[1][0]); ok &= abs(c/top-1) < 1e-6
    return ok, f"eigenvalue at the transition of the BdG solution (must be 1): {', '.join(out)}; repulsive Hubbard model: {c:.5f} (own {top:.5f})"

@check("V29-4", "definition: a uniform lattice written with two sites per cell has half the phase stiffness per (doubled) cell along x and twice along y; own calculation: second derivative of the BdG grand potential in a phase twist, with the relative phases of the orbitals at their minimum")
def _():
    from equipoise.spin_orbit_pairing import SpinorTightBinding as T, run_spinful_nambu_bdg as bdg, compute_quantum_geometric_superfluid_weight as sw
    rng = _rng(4); tx, ty = rng.uniform(80, 110), rng.uniform(50, 80); mu = rng.uniform(-90, -30); U = rng.uniform(180, 220); kw = dict(pairing_u_attr_meV=U, kT=5., mu=mu, max_iter=4000, tol=1e-11); z = np.zeros((2, 2)); n = 8
    J = lambda s, nk: np.asarray(sw(bdg(s, nk=nk, **kw)).phase_stiffness_total_meV)
    R = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
    def two(t1, t2): return [np.array([[0, -t1], [-t1, 0.]]), np.array([[0, 0], [-t2, 0.]]), np.array([[0, -t2], [0, 0.]]), -ty*np.eye(2), -ty*np.eye(2)]
    a = J(T.from_spinless_wannier(_band(tx, ty, 0.)), (2*n, n)); b = J(T.from_spinless_wannier(_wannier(R, two(tx, tx))), (n, n)); e1 = max(abs(b[0, 0]/(a[0, 0]/2)-1), abs(b[1, 1]/(2*a[1, 1])-1))
    # dimerised lattice, own calculation
    h = two(tx, .5*tx); s = T.from_spinless_wannier(_wannier(R, h)); r = bdg(s, nk=(n, n), **kw); d = np.real([r.delta_k[0, 0, 0, 1], r.delta_k[0, 0, 2, 3]]); k = 2*np.pi*np.arange(n)/n; kx, ky = [x.ravel() for x in np.meshgrid(k, k, indexing="ij")]; RR = np.array(R)[:, :2]; H = np.array([np.kron(x, S0) for x in h])
    def om(Q, ph):
        f = lambda s: np.einsum("kr,rab->kab", np.exp(1j*(s*np.stack([kx, ky], 1)+np.array([Q, 0])/2)@RR.T), H)-mu*np.eye(4); B = np.zeros((n*n, 8, 8), complex); D = np.kron(np.diag(d*np.exp([.5j*ph, -.5j*ph])), ISY)
        B[:, :4, :4] = f(1); B[:, 4:, 4:] = -np.swapaxes(f(-1), 1, 2); B[:, :4, 4:] = D; B[:, 4:, :4] = D.conj().T; x = abs(np.linalg.eigvalsh(B))/10.; return -2.5*np.mean(np.sum(x+np.log1p(np.exp(-2*x)), 1))
    q = .02; A = (om(q, 0)+om(-q, 0)-2*om(0, 0))/q**2; C = (om(q, q)-om(q, -q)-om(-q, q)+om(-q, -q))/4/q**2; B2 = (om(0, q)+om(0, -q)-2*om(0, 0))/q**2; o = A-C*C/B2; c = np.asarray(sw(r).phase_stiffness_total_meV)[0, 0]
    return e1 < 1e-5 and abs(c/o-1) < 1e-3, f"uniform lattice with a doubled cell: J_xx {b[0, 0]:.4f} (must be {a[0, 0]/2:.4f}), J_yy {b[1, 1]:.4f} (must be {2*a[1, 1]:.4f}) meV; dimerised lattice: J_xx {c:.4f} (own {o:.4f}; own with fixed relative phase {A:.4f})"

def _graded(n):
    """midpoint rule on (-1/2, 1/2), dense around 0"""
    x = (np.arange(n)+.5)/n*2-1; b = 11.; return np.sinh(b*x)/np.sinh(b)/2, b*np.cosh(b*x)/np.sinh(b)/n
def _fm(D, J, dim, n):
    """own: energies per unit of <S^z> of the ferromagnet on a square or cubic lattice, coupling -J per bond, extra J_zz of -D/(2 dim) per bond"""
    y, w = _graded(n); c = 2*J*(1-np.cos(2*np.pi*y)); e, W = D+c, w
    for _ in range(dim-1): e, W = (e[..., None]+c), W[..., None]*w
    return e.ravel(), W.ravel()
def _callen(S, p):
    n = 2*S+1; r = p/(1+p); return ((S-p)+(S+1+p)*r**n)/(1-r**n) if p < 1e3 else S*(S+1)/3/(p+.5)
def _own_tc(S, e, W): return S*(S+1)/3/np.sum(W/e)/KB
def _own_m(S, e, W, T):
    lo, hi = 1e-9, S/T   # x = m/T
    for _ in range(45):
        x = (lo+hi)/2
        if _callen(S, float(np.sum(W/np.expm1(np.minimum(700, e*x/KB)))))/x > T: lo = x
        else: hi = x
    return lo*T
def _layer(S, J, D, **kw):
    from equipoise.vdw_magnetism import VdWLayerSpec
    return VdWLayerSpec(lattice="square", spin_s=S, j1_iso_meV=-J, j1_xxz_delta_meV=-D/4, **kw)

@check("V29-5", "own calculation: Callen-Tyablikov magnetization of the square-lattice ferromagnet with a small and a large anisotropy, integrals on a graded mesh, magnetization from a one-line root search at the same T/T_c; definition: a ferromagnet has <S^z> = S at T = 0, also the isotropic one in two dimensions")
def _():
    from equipoise.vdw_magnetism import build_vdw_multilayer_lswt as build, scan_tyablikov_magnetization as scan
    rng = _rng(5); z = np.array([[0, 0, 1.]]); bad = []; out = []; S = float(rng.choice([1., 1.5, 2.])); J = rng.uniform(1.5, 2.5)
    for D, fr in ((.004*J, (.5, .8)), (.8*J, (.6, .998))):
        e, W = _fm(D, J, 2, 500); tc = _own_tc(S, e, W); m = build(_layer(S, J, D)); g = scan(m, [.5*tc], spin_dirs=z, nk=24)["tc_K"]
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); r = scan(m, np.array(fr)*g, spin_dirs=z, nk=24)["sublattice_magnetization"][:, 0]
        for x, c in zip(fr, r):
            o = _own_m(S, e, W, x*tc); out.append(f"{c:.3f} ({o:.3f})")
            if not abs(c-o) < .03*S: bad.append(x)
    m0 = float(scan(build(_layer(S, J, 0.)), [0.], spin_dirs=z, nk=12)["sublattice_magnetization"][0, 0])
    return not bad and abs(m0-S) < 1e-6, f"S = {S}: {len(bad)} of 4 moments off by more than 3 % of S; code (own) at 0.5, 0.8 T_c (small gap), 0.6, 0.998 T_c (large gap): {', '.join(out)}; isotropic ferromagnet at T = 0: {m0:.3f}"

@check("V29-6", "own calculation: T_c = S(S+1) / (3 k_B <1/w>) of the simple cubic and the square-lattice ferromagnet for small gaps, integral on a graded mesh; gapless cubic case: Watson integral 0.505462. The result is within 4 % for every gap")
def _():
    from equipoise.vdw_magnetism import build_vdw_multilayer_lswt as build, solve_tyablikov_callen_tc as tc, VdWInterlayerSpec
    rng = _rng(6); S = float(rng.choice([1., 1.5, 2.])); J = rng.uniform(1.5, 2.5); z = np.array([[0, 0, 1.]]); out = []; bad = 0
    for D in (0., 3e-6*J, 3e-3*J, .03*J):
        o = S*(S+1)/3/(.505462/(2*J))/KB if D == 0 else _own_tc(S, *_fm(D, J, 3, 120)); c = tc(build(_layer(S, J, D), periodic_c=True, interlayer_spec=VdWInterlayerSpec(j_perp_iso_meV=-J, c_spacing_angstrom=1.)), spin_dirs=z, nk=12).tc_K; bad += not abs(c/o-1) < .04; out.append(f"{c:.1f} ({o:.1f})")
    two = []
    for D in (1e-4*J, 1e-2*J): o = _own_tc(S, *_fm(D, J, 2, 500)); c = tc(build(_layer(S, J, D)), spin_dirs=z, nk=30).tc_K; bad += not abs(c/o-1) < .04; two.append(f"{c:.2f} ({o:.2f})")
    return not bad, f"{bad} of 6 off by more than 4 %; T_c in K, code (own), cubic with gap/(J S) = 0, 3e-6, 3e-3, 0.03: {', '.join(out)}; square with 1e-4, 1e-2: {', '.join(two)}"

@check("V29-7", "definition: a ferromagnet in a field along its moments has <S^z> > 0 at every temperature, so there is no transition temperature: NaN or a clear refusal (ValueError). Control: a finite T_c without the field")
def _():
    from equipoise.vdw_magnetism import build_vdw_multilayer_lswt as build, solve_tyablikov_callen_tc as tc
    rng = _rng(7); z = np.array([[0, 0, 1.]]); out = []; ok = 0 < tc(build(_layer(1.5, 2., .8)), spin_dirs=z, nk=8).tc_K < 1e3
    for D in (0., .8):
        for B in (rng.uniform(.5, 2), rng.uniform(5, 12)):
            try: t = tc(build(_layer(1.5, 2., D), field_T=(0, 0, B)), spin_dirs=z, nk=8).tc_K
            except ValueError: continue
            if not math.isnan(t): ok = False; out.append(f"{'isotropic' if D == 0 else 'anisotropic'}, {B:.1f} T: {t:.1f} K")
    return ok, f"{len(out)} of 4 cases give a T_c" + (f": {'; '.join(out)}" if out else "")

@check("V29-8", "own sums over neighbours: energy of the uniform and the 120 degree state of the triangular lattice with J1, J2 and J3; definition: a parameter that a lattice does not know (Kitaev, Gamma and Dzyaloshinskii-Moriya terms outside the honeycomb lattice) changes the couplings or is refused (ValueError)")
def _():
    from equipoise.vdw_magnetism import VdWLayerSpec as L, build_vdw_multilayer_lswt as build
    rng = _rng(8); bad = []; n = 0
    for sg in (-1, 1):
        J1, J2, J3 = sg*rng.uniform(1, 2), rng.uniform(.1, .5), rng.uniform(.1, .5); m = build(L(lattice="triangular", spin_s=1.5, j1_iso_meV=J1, j2_iso_meV=J2, j3_iso_meV=J3)); N = m.num_sublattices; pos = np.asarray(m.sublattice_positions)
        for nm, q, own in (("uniform", 0., 3*(J1+J2+J3)), ("120 degree", 4*np.pi/3, -1.5*J1+3*J2-1.5*J3)):
            if nm != "uniform" and N != 3: continue
            E = sum(np.asarray(b.j_meV)[0, 0]*np.cos(q*np.asarray(b.delta_pos)[0]) for b in m.bonds)/N; n += 1   # spiral with wave vector (4 pi/3, 0)
            if abs(E-own) > 1e-9: bad.append(f"triangular, J1 {'< 0' if sg < 0 else '> 0'}, {nm} state: {E:.3f} instead of {own:.3f} meV")
    for lat in ("square", "triangular"):
        for p in ("kitaev_K_meV", "gamma_offdiag_meV", "dm_z_meV"):
            n += 1; f = lambda x: sorted(tuple(np.round(np.asarray(b.j_meV), 12).ravel()) for b in build(L(lattice=lat, **{p: x})).bonds)
            try: same = f(0.) == f(1.7)
            except ValueError: continue
            if same: bad.append(f"{lat}, {p}: no effect")
    return not bad, f"{len(bad)} of {n} wrong" + (f"; e.g. {'; '.join(bad[:4:3] or bad)}" if bad else "")

@check("V29-9", "definition: energies made from known couplings on four sites give the couplings back; the bonds given as bond_shells are part of the fit in every mode, or are refused (ValueError)")
def _():
    from equipoise.vdw_magnetism import SpinConfigEnergySample as C, fit_four_state_anisotropic_exchange as fit
    rng = _rng(9); J = rng.normal(size=(3, 3)); Jb = rng.uniform(.5, 1.5); D = .3; other = [(1, 2), (2, 3), (3, 0)]; s = []
    for _ in range(40):
        v = rng.normal(size=(4, 3)); v *= 1.5/np.linalg.norm(v, axis=1)[:, None]; s.append(C(v, float(-1e4+v[0]@J@v[1]+Jb*sum(v[a]@v[b] for a, b in other)+D*np.sum(v[:, 2]**2))))
    ctrl = [C(q.spin_vectors, float(-1e4+q.spin_vectors[0]@J@q.spin_vectors[1]+D*np.sum(q.spin_vectors[:, 2]**2))) for q in s]; e0 = abs(fit(ctrl, mode="full_3x3_target_bond")["j_tensor_3x3_meV"]-J).max()
    try: e = abs(fit(s, mode="full_3x3_target_bond", bond_shells=[other])["j_tensor_3x3_meV"]-J).max()
    except ValueError as x: return e0 < 1e-8, f"refused: {str(x)[:80]}"
    return e < 1e-8 and e0 < 1e-8, f"largest error of the coupling tensor {e:.2g} meV (without other bonds {e0:.0e})"

@check("V29-10", "closed formula for two layers with moments S, coupling J S^2 and anisotropy K S^2: spin flop at g mu_B B S = 2 sqrt(K(J-K)) S^2 for K < J/2, spin flip at J S^2 for K > J/2; continuous canting and saturation are no jumps. The list of transition fields has exactly this one field for every step of the scan")
def _():
    from equipoise.vdw_magnetism import VdWLayerSpec as L, VdWInterlayerSpec as I, scan_vdw_metamagnetic_field as scan
    rng = _rng(10); bad = []; out = []
    for ratio, steps in ((rng.uniform(.008, .014), (5,)), (rng.uniform(.03, .12), (4,)), (rng.uniform(1.5, 3), (5,))):
        S, Jp = 1.5, rng.uniform(.25, .35); K = ratio*Jp; b = Jp*S*S if ratio > .5 else 2*math.sqrt(K*(Jp-K))*S*S; B = b/(2*MUB*S); Bs = 2*(Jp-K)*S/(2*MUB); top = rng.uniform(1.15, 1.35)*max(B, Bs)
        for n in steps:
            f = np.linspace(0, top, n); st = f[1]; r = scan(L(lattice="square", spin_s=S, j1_iso_meV=-.05, sia_D_meV=-K/(1-1/(2*S))), n_layers=2, interlayer_spec=I(j_perp_iso_meV=Jp), fields_T=f)["transition_fields_T"]; ok = len(r) == 1 and abs(r[0]-B) <= st/2+1e-9; bad += [] if ok else [n]; out.append(f"{np.round(r, 2).tolist()} (step {st:.1f} T, right {B:.2f})")
    return not bad, f"{len(bad)} of 3 lists wrong; in T: {'; '.join(out)}"

@check("V29-11", "own search with the mean-field solutions of the same module: on cooling from T_1/2 the high-spin state is lost at the first temperature without two solutions. That is the lower limit of the hysteresis; if there is none, the width is not a finite number (NaN, infinity or None, never 0)")
def _():
    from equipoise.spin_crossover import SpinStateSpec as P, SpinCrossoverModel as M, compute_sco_coexistence_and_hysteresis as co, solve_sco_mean_field as mf
    rng = _rng(11); bad = []; kinds = [0, 0, 0]
    for lo_, hi_ in ((.75, .95), (1.015, 1.06), (1.015, 1.06), (1.2, 1.3), (1.2, 1.3)):
        E = rng.uniform(40, 80); G = E*rng.uniform(lo_, hi_); m = M(P("L", 0., 1, 0., 46.), P("H", 2., 3, E, 52.), cooperativity_gamma_meV=G); c = co(m, pressure_GPa=0.); T = c.t_half_K*np.arange(.9995, .0004, -.001); lost = next((x for x in T if not mf(m, x).bistable), None); w = c.hysteresis_width
        kinds[2 if lost is None else (1 if mf(m, .01).bistable else 0)] += 1
        if lost is None: good = w is None or not math.isfinite(w)
        else: good = c.t_down_K is not None and abs(c.t_down_K-lost) < 2e-3*c.t_half_K and abs(w-(c.t_up_K-c.t_down_K)) < 1e-9
        if not good: bad.append(f"Gamma/dE = {G/E:.2f}: lower limit {c.t_down_K if c.t_down_K is None else round(c.t_down_K, 1)}, width {w:.1f} K, right lower limit {'none' if lost is None else round(lost, 1)}")
    return not bad and kinds[0] > 0 and kinds[2] > 0, f"{len(bad)} of 5 wrong (lost once: {kinds[0]}, lost, and metastable again near T = 0: {kinds[1]}, never lost: {kinds[2]})" + (f"; e.g. {'; '.join(bad[::max(1, len(bad)-1)])}" if bad else "")

@check("V29-12", "closed formulas: with negative cooperativity G the ground state has the fraction (1 + dE/G)/2 between 0 and 1; the magnetic ordering temperature solves T = T_c0 (gamma(T) - p_c)/(1 - p_c) also where the magnetic state exists only at finite temperature")
def _():
    from equipoise.spin_crossover import SpinStateSpec as P, SpinCrossoverModel as M, scan_sco_magnetic_phase_diagram as scan, solve_sco_mean_field as mf
    rng = _rng(12); bad = []; n = 0; far = 0.
    for _ in range(4):
        E, G = rng.uniform(-30, 30), -rng.uniform(40, 80); g = mf(M(P("L", 0., 1, 0., 46.), P("H", 2., 1, E, 52.), cooperativity_gamma_meV=G), 0.).gamma_equilibrium; o = (1+E/G)/2; n += 1
        if abs(g-o) > 1e-9: bad.append(f"T = 0, G = {G:.0f}, dE = {E:.0f} meV: {g:.3f} instead of {o:.3f}")
    for _ in range(4):
        E, T0, pc = rng.uniform(3, 8), rng.uniform(150, 250), rng.uniform(.3, .5); m = M(P("L", 0., 1, 0., 46.), P("H", 2., 3, E, 52.), hs_magnetic_tc0_K=T0, percolation_threshold=pc); t = float(scan(m, [0.])["t_mag_K"][0]); o = lambda x: T0*(1/(1+math.exp(E/KB/x)/15)-pc)/(1-pc)-x; lo, hi = T0*.3, T0
        for _ in range(50):
            x = (lo+hi)/2
            if o(x) >= 0: lo = x
            else: hi = x
        n += 1; far = max(far, abs(t-lo))
        if abs(t-lo) > 1e-3: bad.append(f"ordering temperature {t:.2f} instead of {lo:.2f} K")
    return not bad, f"{len(bad)} of {n} wrong" + (f"; e.g. {bad[0]}; {bad[-1]}" if bad else f"; ordering temperature within {far:.0e} K")

@check("V29-13", "closed formula: without coupling between the sites the lattice model is the free ion, for every field and also if the low-spin state has a moment; definition: cooperativity_gamma_meV of the model changes the result or is refused (ValueError)")
def _():
    from equipoise.spin_crossover import SpinStateSpec as P, SpinCrossoverModel as M, LatticeSCOSpec as La, exact_enumerate_2d_sco_cluster as ex, run_2d_spin_crossover_mc as mc
    rng = _rng(13); bad = []; n = 0; Z = lambda S, x: sum(math.exp(x*(m-S)) for m in np.arange(-S, S+.5))
    for a, b in ((0., 2.), (.5, 2.5), (1., 2.)):
        T, B, E = rng.uniform(4, 15), rng.uniform(5, 14), rng.uniform(1, 4); x = 2*MUB*B/KB/T; r = 3*Z(b, x)/Z(a, x)*math.exp(-E/KB/T+x*(b-a)); o = r/(1+r); la = La(model=M(P("L", a, 1, 0., 46.), P("H", b, 3, E, 52.)), l1=2, l2=2); g = ex(la, T, 0., B)["gamma_hs"]; q = mc(la, [T], 0., B, n_therm=50, n_sweeps=1200, seed=int(rng.integers(1 << 30))); n += 2
        if abs(g-o) > 1e-6: bad.append(f"S = {a}/{b}, {T:.0f} K, {B:.0f} T: {g:.3f} instead of {o:.3f}")
        if abs(q.gamma_hs[0]-o) > 5*math.sqrt(o*(1-o)/4800)+1e-3: bad.append(f"Monte Carlo {q.gamma_hs[0]:.3f} instead of {o:.3f}")
    m = lambda G: La(model=M(P("L", 0., 1, 0., 46.), P("H", 2., 3, 60., 52.), cooperativity_gamma_meV=G), l1=2, l2=2); n += 1
    try:
        if ex(m(50.), 250.)["gamma_hs"] == ex(m(0.), 250.)["gamma_hs"]: bad.append("cooperativity_gamma_meV has no effect")
    except ValueError: pass
    return not bad, f"{len(bad)} of {n} wrong" + (f"; e.g. {bad[0]}; {bad[-1]}" if bad else "")

@check("V29-14", "exact diagonalization of the 3d^n ion with crystal field, spin-orbit coupling and field (the matrix of single_ion plus the Zeeman term); entropy is never negative; definition: the low-spin state has the smaller spin, or the input is refused (ValueError)")
def _():
    from equipoise.spin_crossover import build_3d_cef_spin_crossover_model as build
    from equipoise.single_ion import solve_single_ion
    rng = _rng(14); bad = []; n = 0
    for sh, Dl, Dh in (("d6", 2600., 900.), ("d5", 3500., 900.)):
        soc = rng.uniform(40, 60); kw = dict(soc_meV=soc, racah_B_meV=110., racah_C_meV=430., volume_ls_A3=46., volume_hs_A3=52., delta_e0_hl_meV=60., multiplet_window_meV=400.); m = build(sh, ten_Dq_ls_meV=Dl, ten_Dq_hs_meV=Dh, **kw)
        for st, D in ((m.low_spin, Dl), (m.high_spin, Dh)):
            r = solve_single_ion({"shell": sh, "energy_unit": "meV", "crystal_field": {"ten_Dq": D, "racah_B": 110., "racah_C": 430.}, "soc": soc}); v = np.asarray(r.eigenvectors); H = v@np.diag(np.asarray(r.energies_meV)-r.energies_meV[0])@v.conj().T; Mz = np.asarray(r.model.Mz)
            def F(T, B): e = np.linalg.eigvalsh(H-MUB*B*Mz); return e[0]-KB*T*math.log(np.sum(np.exp(-(e-e[0])/KB/T)))
            for T in (2., 30.):
                B = rng.uniform(8, 14); o = F(T, B)-F(T, 0.); c = st.free_energy_meV(T, 0., B)-st.free_energy_meV(T, 0., 0.); s = st.entropy_meV_per_K(T, B)/KB; n += 1
                if abs(c-o) > .02*abs(o)+.01 or s < -1e-6: bad.append(f"{sh}, S = {st.spin_s}, {T:.0f} K, {B:.0f} T: {c:.3f} instead of {o:.3f} meV, entropy {s:.2f} k_B")
    n += 1
    try: x = build("d6", ten_Dq_ls_meV=900., ten_Dq_hs_meV=2600., **kw); bad.append(f"exchanged crystal fields accepted: 'low spin' S = {x.low_spin.spin_s}, 'high spin' S = {x.high_spin.spin_s}")
    except ValueError: pass
    return not bad, f"{len(bad)} of {n} wrong" + (f"; e.g. {'; '.join(bad[-4::3])}" if bad else "")

@check("V29-15", "closed formula: average of v/|q| over the square Brillouin zone = v 2 ln(1+sqrt 2)/pi; definition: without screening the ratio of screened to bare interaction is 1; a negative or undefined strength or length has no result (ValueError)")
def _():
    from equipoise.spin_orbit_pairing import compute_2d_crpa_screened_interactions as crpa
    rng = _rng(15); w = _wannier([(0, 0, 0)], [np.diag([0., -9e4])]); U, v = rng.uniform(800, 1500), rng.uniform(300, 700); bad = []; f = lambda **k: crpa(w, **{**dict(target_orbitals=(0,), u_bare_onsite_meV=U, v_2d_long_range_meV=v, nk=12), **k}); r = f(); ex = v*2*math.log(1+math.sqrt(2))/math.pi; got = float(r.u_eff_target_onsite_meV[0])-U; x = float(r.screening_ratio_u_eff_over_bare[0])
    ok = abs(got/ex-1) < .02 and abs(x-1) < 1e-6
    for k in (dict(v_2d_long_range_meV=-500.), dict(v_2d_long_range_meV=math.nan), dict(screening_length_r_star_cell=-1.), dict(screening_length_r_star_cell=math.nan)):
        try: f(**k); bad.append(str(k))
        except ValueError: pass
    return ok and not bad, f"long-range part of the local interaction {got:.1f} meV (right {ex:.1f}), ratio without screening {x:.3f}; {len(bad)} of 4 inputs without meaning accepted"

@check("V29-16", "own calculation: all pairing eigenvalues of the one-band Hubbard model without spin-orbit coupling; each triplet eigenvalue is threefold (sixfold for p waves on the square lattice). The list of the solver is the same list, also on a mesh above 512 pair states")
def _():
    from equipoise.spin_orbit_pairing import SpinorTightBinding as T, compute_spinful_pauli_rpa as rpa, solve_spin_orbit_pairing_gap as gap
    from equipoise.fluctuation_pairing import hubbard_kernel
    rng = _rng(16); out = []; ok = True
    for n in (10, 12, 14, 16):
        tx, ty, tp, mu, kT = *[rng.uniform(80, 110)]*2, rng.uniform(-25, 0), rng.uniform(-60, 0), rng.uniform(15, 25); U = 100.; _o, a = _dense_lambda(tx, ty, tp, mu, U, kT, n); U *= rng.uniform(.6, .85)/a; (s, t), _a = _dense_lambda(tx, ty, tp, mu, U, kT, n); o = np.sort(np.r_[s, np.repeat(t, 3)])[::-1][:10]
        m = T.from_spinless_wannier(_band(tx, ty, tp)); K = hubbard_kernel([0], U=U); c = np.asarray(gap(m, rpa(m, K, nk=n, kT=kT, mu=mu), K, n_eig=10).eigenvalues); c, o = c/c[0], o/o[0]   # shapes only: the common factor is V29-3
        miss = int(np.sum(abs(c-o) > 1e-6)); ok &= miss == 0; out.append(f"mesh {n}: {miss} of 10 differ")
    return ok, "; ".join(out)

@check("V29-17", "definition: a quantity that is not a finite number, an unknown name, a gap that violates the Pauli principle, two different gaps at once and a simulation without measurements have no result: a clear refusal (ValueError) or NaN. Control: the same calls with ordinary input")
def _():
    from equipoise import spin_orbit_pairing as p, spin_crossover as s, vdw_magnetism as v
    nan, inf = math.nan, math.inf; w = _band(100., 100., 0.); st = p.SpinorTightBinding.from_spinless_wannier(w); la = s.LatticeSCOSpec(model=s.SpinCrossoverModel(s.SpinStateSpec("L", 0., 1, 0., 46.), s.SpinStateSpec("H", 2., 3, 60., 52.)), l1=2, l2=2); mod = v.build_vdw_multilayer_lswt(_layer(1.5, 2., .8)); z = np.array([[0, 0, 1.]])
    H = lambda **k: p.SpinorTightBinding.from_spinless_wannier(w, **k).hamiltonian_and_derivatives_2d(4)[0]; bdg = lambda **k: p.run_spinful_nambu_bdg(st, **{**dict(nk=4), **k}).evals
    cases = [(f"{a} = nan", lambda x, a=a: H(**{a: x}), nan, 5.) for a in ("ising_soc", "rashba_soc")]
    cases += [("Zeeman energy = nan", lambda x: H(zeeman_field_meV=(x, 0, 0)), nan, 5.), ("ising_bond_axis = 'z'", lambda x: H(ising_soc=5., ising_bond_axis=x), "z", "y"), ("flat band, m_mass = nan", lambda x: p.SpinorTightBinding.two_band_topological_flat_band(nk_flatten=5, m_mass=x).wtb.h_r_meV, nan, 1.3), ("BdG, mu = nan", lambda x: bdg(mu=x), nan, 1.), ("BdG, kT = nan", lambda x: bdg(kT=x), nan, 1.),
        ("critical field, mu = nan", lambda x: p.compute_ising_pauli_critical_field(st, kT_c0=30., nk=6, mu=x)["b_c2_T"], nan, 1.), ("critical field, g_factor = inf", lambda x: p.compute_ising_pauli_critical_field(st, kT_c0=30., nk=6, g_factor=x)["b_c2_T"], inf, 2.),
        ("gap 5 sigma_x at every k", lambda x: bdg(delta_k_meV=np.broadcast_to(5*x, (4, 4, 2, 2))), SX, ISY), ("fixed gap and attraction", lambda x: bdg(uniform_singlet_gap_meV=3., pairing_u_attr_meV=x), 150., None),
        ("Monte Carlo, n_sweeps = 0", lambda x: s.run_2d_spin_crossover_mc(la, [300.], n_therm=5, n_sweeps=x).gamma_hs, 0, 24), ("T_c, tol = nan", lambda x: v.solve_tyablikov_callen_tc(mod, spin_dirs=z, nk=6, tol=x).tc_K, nan, 1e-8), ("T_c, gap tolerance = nan", lambda x: v.solve_tyablikov_callen_tc(mod, spin_dirs=z, nk=6, mermin_wagner_gap_tol_meV=x).tc_K, nan, 1e-6)]
    bad = []; ctrl = []
    for nm, f, x, good in cases:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if not np.all(np.isfinite(np.asarray(f(good), complex))): ctrl.append(nm)
            try: r = np.asarray(f(x), complex)
            except ValueError: continue
            if r.size == 0 or np.any(np.isfinite(r)): bad.append(nm)
    return not bad and not ctrl, f"{len(bad)} of {len(cases)} accepted" + (f": {'; '.join(bad)}" if bad else "") + (f"; control WRONG: {ctrl}" if ctrl else "")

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
