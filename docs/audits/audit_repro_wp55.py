#!/usr/bin/env python3
"""Acceptance checks of the series V33 (work package WP55, see AUDIT_HANDOFF_WP55.md), written against main f78043d
(first audit of src/equipoise/tpsc_correlations.py).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp55.py [ID ...]
References: own calculations written for this file (Lindhard sums over all pairs of momenta, dense gap matrices, a lattice
Green function for the critical part of the momentum sum), exact identities. Energies in units of the hopping t.
AUDIT_SEED=<integer> (default 33) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the check with at least three seeds. Do not tune the code or this file to make a check pass.
"""
import math, os, sys, time, warnings
import numpy as np
from numpy.polynomial.legendre import leggauss
SEED = int(os.environ.get("AUDIT_SEED", "33"))
CHECKS = []
warnings.simplefilter("ignore")
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco
def _rng(k): return np.random.default_rng([SEED, 3300+k])
def _mod():
    from equipoise import tpsc_correlations as t
    from equipoise.fluctuation_pairing import FluctuationPairingRefusal, layered_stack_wannier
    from equipoise.spin_orbit_pairing import SpinorTightBinding
    return t, t.quasi2d_periodic_wannier, SpinorTightBinding.from_spinless_wannier, layered_stack_wannier, FluctuationPairingRefusal

# ---- own single-band TPSC: explicit k sums, explicit Matsubara sum with the chi0 ~ c2/W^2 tail ----
def fermi(x): return .5*(1-np.tanh(.5*np.clip(x, -700, 700)))
def band(nk, tp=0., tz=0.):
    k = np.meshgrid(*[2*np.pi*np.arange(n)/n for n in nk], indexing="ij"); e = -2*(np.cos(k[0])+np.cos(k[1]))-4*tp*np.cos(k[0])*np.cos(k[1])
    return e-2*tz*np.cos(k[2]) if len(nk) == 3 else e
def root(f, lo, hi, it=80):     # f changes from positive to negative
    for _ in range(it):
        m = .5*(lo+hi)
        if f(m) > 0: lo = m
        else: hi = m
    return .5*(lo+hi)
def chem(e, n, T): return root(lambda m: n-2*fermi((e-m)/T).mean(), e.min()-40*T-1, e.max()+40*T+1, 100)
class Own:
    def __init__(s, e, n, U, T, nw=1500):
        s.e, s.n, s.U, s.T = e, n, U, T; s.mu = chem(e, n, T); x = e-s.mu; f = fermi(x/T); d = e.ndim; W2 = (2*np.pi*T*np.arange(nw))**2; X = []; et = []; c2 = []
        for q in np.ndindex(*e.shape):
            y, g = (np.roll(a, [-b for b in q], axis=tuple(range(d))) for a in (x, f)); de, df = (y-x).ravel(), (f-g).ravel(); eq = abs(de) < 1e-9; p = np.where(eq, 0, de*df)
            v = (p[None]/(de[None]**2+W2[:, None]+(W2[:, None] == 0)*eq[None])).mean(1); v[0] += np.where(eq, (f*(1-f)).ravel()/T, 0).mean(); X.append(v); et.append((f*(1-g)).mean()); c2.append(p.mean())
        s.X = np.array(X).T; s.et = np.mean(et); s.c2 = np.array(c2); s.far = 2*np.pi*T*np.arange(nw, 60000)
        Dm = max(0., n-1); D = lambda u: Dm+(n*n/4-Dm)*u/U
        s.us = root(lambda u: n/2-s.loc(u, 1)-D(u), 0., (1-1e-13)/s.X[0].max()); s.D = D(s.us); s.uc = root(lambda u: s.loc(u, -1)+(n*n-n)/2-s.D, 0., 1e4)
        s.sp, s.ch = (s.X[0]/(1-g*u*s.X[0]) for u, g in ((s.us, 1), (s.uc, -1)))
    def loc(s, u, g):
        z = s.X/(1-g*u*s.X)-s.X; c = s.c2.mean(); w = s.far**2
        return s.et+s.T*(z[0].mean()+2*z[1:].sum(0).mean()+2*sum((np.mean(s.c2**(k+1))*(g*u)**k/w**(k+1)).sum() for k in (1, 2, 3)))
def gap_matrix(e, mu, T, v, sign):   # eigenvalues of -sqrt(P) V sqrt(P)/N in the space of even (+1) or odd (-1) gaps; v on the q mesh
    nk = e.shape; ij = np.indices(nk).reshape(len(nk), -1).T; x = (e-mu).ravel(); small = abs(x) < 1e-9; P = np.where(small, .25/T, np.tanh(np.where(small, 1, x)/(2*T))/(2*np.where(small, 1, x)))
    q = (ij[:, None]-ij[None])%np.array(nk); M = -v.reshape(nk)[tuple(q.transpose(2, 0, 1))]*np.sqrt(np.outer(P, P))/len(ij); im = np.ravel_multi_index(tuple((-ij.T)%np.array(nk)[:, None]), nk)
    B = np.eye(len(ij)); B = .5*(B+sign*B[im]); w, Q = np.linalg.eigh(B); Q = Q[:, w > .5]; return np.sort(np.linalg.eigvalsh(Q.T@M@Q))[::-1]

# ---- own ordering temperature: chi0 from imaginary time, critical part of the q sum = lattice Green function ----
def rev(a): return np.roll(a[::-1, ::-1, ::-1], 1, (0, 1, 2))
def ibes(z):    # exp(-z) I0(z)
    z = np.asarray(z, float); th = (np.arange(400)+.5)*np.pi/400; b = np.maximum(z, 300.); return np.where(z < 300, np.exp(np.minimum(z, 300.)[..., None]*(np.cos(th)-1)).mean(-1), (1+1/(8*b)+9/(128*b*b))/np.sqrt(2*np.pi*b))
def watson(a):  # mean over the Brillouin zone of 1/sum_i 2 a_i (1-cos q_i)
    g, w = leggauss(24); ed = np.r_[0., np.geomspace(1e-3/max(a), 1e6/min(a), 60)]; s = 2/np.sqrt(ed[-1])/np.prod(np.sqrt(4*np.pi*np.array(a)))
    for lo, hi in zip(ed[:-1], ed[1:]): s += .5*(hi-lo)*(w@np.prod([ibes((lo+hi+(hi-lo)*g)*x) for x in a], 0))
    return s
def excess(nk, T, U, tz, nw=24):   # half filling, t'=0: n/2 - local spin sum - D at U_sp = u_crit; negative above the ordering temperature
    e = band(nk, 0., tz); b = 1/T; N = e.size; x = e; f = fermi(x/T); F = np.fft.fftn; I = lambda p, r: np.fft.ifftn(rev(F(p))*F(r)).real/N; g, w = leggauss(10)
    ed = np.r_[0., b*2.**-np.arange(11, 5, -1.), b*np.arange(2, 32)/64]; W = 2*np.pi*T*np.arange(nw); X = np.zeros((nw,)+nk); fw = lambda t: np.exp(t*x-np.logaddexp(0, x*b)); bw = lambda t: np.exp(-t*x-np.logaddexp(0, -x*b))
    for lo, hi in zip(ed[:-1], ed[1:]):
        for t, c in zip(.5*(lo+hi)+.5*(hi-lo)*g, .5*(hi-lo)*w): X += (np.cos(W*t)*c)[:, None, None, None]*(I(fw(t), bw(t))+I(fw(b-t), bw(b-t)))
    c2 = 2*I(f, x)-2*(x*f).mean(); q = np.unravel_index(np.argmax(X[0]), nk); u = 1/X[0].max(); j = 2*np.pi*T*np.arange(nw, 20000.); lam = u*X[0]; a = []
    for ax in range(3): p = [np.roll(lam, s, ax)[q] for s in (1, -1)]; a.append((1-.5*sum(p))/(2*(1-math.cos(2*np.pi/nk[ax]))))
    E = sum(2*c*(1-np.cos(k)) for c, k in zip(a, np.meshgrid(*[2*np.pi*(np.arange(m)-r)/m for m, r in zip(nk, q)], indexing="ij"))); z = E < 1e-13; safe = np.where(z, 1, E); reg = np.where(z, 0, 1/np.where(z, 1, 1-lam)-1/safe)
    st = (reg.mean()+watson(a)-1)/u-X[0].mean(); dyn = 2*(X[1:]/(1-u*X[1:])-X[1:]).sum(0).mean()+2*sum((np.mean(c2**(k+1))*u**k*(j**(-2.*(k+1))).sum()) for k in (1, 2, 3))
    return .5-I(fw(0.), bw(0.)).mean()-T*(st+dyn)-.25*u/U
def t_order(nk, U, tz, lo, hi): return root(lambda T: excess(nk, T, U, tz), lo, hi, 9)

@check("V33-1", "own calculation: chi0 by sums over all pairs of momenta, own U_sp and U_ch, dense matrix of the static gap equation; exact identity Tr[Sigma G] = U (D - n^2/4)")
def _():
    t, _, _, lay, _ = _mod(); rng = _rng(1); out = []; bad = []
    for n, T, nk, nf in ((1., rng.uniform(.14, .16), 16, 32), (rng.uniform(.94, .96), rng.uniform(.05, .06), 12, 64)):
        r = t.run_tpsc(lay(t=1., t_prime=0., n_layers=1), U=4., nk=nk, kT=T, density=n, n_freq=nf); g = r.galitskii_migdal_consistency_error; bad.append(not g < .015 or not r.converged); out.append(f"n={n:.3f}, T={T:.3f}: energy error {100*g:.3g} %")
    n, T = rng.uniform(.84, .88), rng.uniform(.03, .04); o = Own(band((6, 6), -.2), n, 4., T); right = gap_matrix(o.e, o.mu, T, 4*(1+1.5*o.us*o.sp-.5*o.uc*o.ch), 1)[0]
    r = t.run_tpsc(lay(t=1., t_prime=-.2, n_layers=1), U=4., nk=6, kT=T, density=n, n_freq=96); got = t.solve_tpsc_pairing_gap(r, vertex_mode="static", greens_mode="bare", n_eig=1).eigenvalues[0]; bad.append(not abs(got-right) < .02*right); out.append(f"static singlet eigenvalue at n={n:.3f}, T={T:.3f}: {got:.4f} (right {right:.4f})")
    return not any(bad), "; ".join(out)

@check("V33-2", "exact identity Tr[Sigma G] = U (D - n^2/4); dense matrix of the static gap equation built from the susceptibilities, U_sp and U_ch of the result itself")
def _():
    t, W, _, _, _ = _mod(); rng = _rng(2); tz = rng.uniform(.6, 1.); nk = (6, 6, 6); w = W(t_z=tz); T0 = t.find_tpsc_3d_ordering_temperature(w, U=4., nk=nk, kT_min=.1, kT_max=2., n_freq=32).kT_sdw_tpsc; out = [f"t_z={tz:.2f}, T_SDW={T0:.4f}"]; bad = []
    for f in (1.01, 1.03):
        r = t.run_tpsc(w, U=4., nk=nk, kT=f*T0, density=1., n_freq=32); g = r.galitskii_migdal_consistency_error; got = t.solve_tpsc_pairing_gap(r, vertex_mode="static", greens_mode="bare", n_eig=1).eigenvalues[0]
        v = 4*(1+1.5*r.u_spin_sites[0]*r.chi_spin_static[..., 0, 0].real-.5*r.u_charge_sites[0]*r.chi_charge_static[..., 0, 0].real); right = gap_matrix(band(nk, 0., tz), 0., r.kT, v, 1)[0]
        bad += [not g < .015, not abs(got-right) < .01*right]; out.append(f"T/T_SDW={f}: energy error {100*g:.3g} %, static eigenvalue {got:.4f} (right {right:.4f})")
    return not any(bad), "; ".join(out)

@check("V33-3", "own calculation: critical part of the momentum sum from the lattice Green function (Watson integral). It reproduces T_N = 0.18 at U = 4, t_z = 1e-3 of Dare and Albinet, Phys. Rev. B 61, 4567 (2000)")
def _():
    t, W, _, _, _ = _mod(); rng = _rng(3); out = []; bad = []
    for tz in (rng.uniform(.03, .06), rng.uniform(.12, .2)):
        right = t_order((20, 20, 8), 4., tz, .12, .3); got = t.find_tpsc_3d_ordering_temperature(W(t_z=tz), U=4., nk=(12, 12, 8), kT_min=.08, kT_max=1., n_freq=16).kT_sdw_tpsc
        bad.append(not abs(got-right) < .05*right); out.append(f"t_z={tz:.3f}: T_SDW={got:.4f} (right {right:.4f})")
    return not any(bad), "U = 4, half filling; "+"; ".join(out)

@check("V33-4", "symmetry: without spin-orbit coupling and field the spinor version equals the scalar one and the three spin directions are equal")
def _():
    t, W, S, _, _ = _mod(); rng = _rng(4); out = []; bad = []
    for tz, T in ((1., rng.uniform(.1, .13)), (rng.uniform(.5, 1.), rng.uniform(.26, .32))):
        w = W(t_z=tz); a = t.run_tpsc(w, U=4., nk=(6, 6, 6), kT=T, density=1., n_freq=24, compute_self_energy=False); b = t.run_spinor_tpsc(S(w), U=4., nk=(6, 6, 6), kT=T, density=1., n_freq=24); c = b.chi_spin_xyz_qmax
        bad += [a.ordered_3d_sdw != b.ordered_3d_sdw, not np.ptp(c) < 1e-6*c.max(), not abs(a.u_spin_sites[0]-b.u_spin_sites[0]) < 1e-5]; out.append(f"t_z={tz:.2f}, T={T:.3f}: ordered {a.ordered_3d_sdw}/{b.ordered_3d_sdw}, U_sp {a.u_spin_sites[0]:.5f}/{b.u_spin_sites[0]:.5f}, chi_xyz {np.round(c, 3)}")
    return not any(bad), "scalar/spinor; "+"; ".join(out)

@check("V33-5", "own two-dimensional calculation; uncoupled layers do not depend on the number of k_z points")
def _():
    t, W, S, _, _ = _mod(); rng = _rng(5); T, U = rng.uniform(.24, .35), rng.uniform(3, 4.5); o = Own(band((6, 6)), 1., U, T, 600); w = W(t_z=0.)
    a = [f(m, U=U, nk=(6, 6, 6), kT=T, density=1., n_freq=48, **k).u_spin_sites[0] for f, m, k in ((t.run_tpsc, w, dict(compute_self_energy=False)), (t.run_spinor_tpsc, S(w), {}))]
    return all(abs(x-o.us) < 1e-4 for x in a), f"t_z=0, U={U:.2f}, T={T:.3f}, 6x6x6: U_sp scalar {a[0]:.5f}, spinor {a[1]:.5f} (right {o.us:.5f})"

@check("V33-6", "own Hartree-Fock moment, the upper limit for a state with fluctuations; exact identity Tr[Sigma G] = U (D - n^2/4). A refusal, NaN or converged = False also passes")
def _():
    t, W, _, _, R = _mod(); rng = _rng(6); U = rng.uniform(2., 2.6); nk = (8, 8, 8); w = W(t_z=1.); T = .3*t.find_tpsc_3d_ordering_temperature(w, U=U, nk=nk, kT_min=.03, kT_max=2., n_freq=24).kT_sdw_tpsc; e = band(nk, 0., 1.)
    E = lambda d: np.sqrt(e*e+d*d); hf = 2/U*root(lambda d: np.mean(np.tanh(E(d)/(2*T))/(2*E(d)))-1/U, 1e-9, U, 60)     # n_up - n_dn
    out = []; bad = []
    for sig in (False, True):
        try: r = t.run_tpsc(w, U=U, nk=nk, kT=T, density=1., n_freq=32, compute_self_energy=sig)
        except R: out.append("refused"); bad.append(False); continue
        m = r.sdw_order_parameter_moment; g = r.galitskii_migdal_consistency_error; bad.append(bool(r.converged and (not m <= 1.02*hf or sig and not g < .015))); out.append(f"converged {r.converged}, n_up - n_dn = {m:.3f} (Hartree-Fock {hf:.3f})"+(f", energy error {100*g:.3g} %" if sig and g is not None else ""))
    return not any(bad), f"U={U:.2f}, T={T:.4f}: "+"; ".join(out)

@check("V33-7", "definition: U_ch solves the local charge sum rule or the model is refused; the energy error compares Tr[Sigma G] with the potential energy of the whole interaction (U, U', J)")
def _():
    from equipoise.abinitio import WannierTightBinding
    t, _, S, _, R = _mod(); rng = _rng(7); d = rng.uniform(.1, .4); out = []; bad = []; h = [np.diag([-d, d])]+[-np.diag([1., .8])]*4
    w = WannierTightBinding(num_wann=2, r_vectors=np.array([(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]), ndegen=np.ones(5, dtype=int), h_r_meV=np.array(h, dtype=complex), orbital_site_indices=[0, 0], orbital_labels=["a", "b"], spinor=False)
    for J in (0., .25):
        for name, f in (("scalar", lambda: t.run_tpsc(w, U=3., J_hund=3*J, nk=8, kT=.3, density=1.6, n_freq=32)), ("spinor", lambda: t.run_spinor_tpsc(S(w), U=3., J_hund=3*J, nk=4, kT=.3, density=1.6, n_freq=16))):
            try: r = f()
            except R: out.append(f"J/U={J:.2f} {name}: refused"); bad.append(False); continue
            g = getattr(r, "galitskii_migdal_consistency_error", None); u = float(np.max(np.abs(r.u_charge_sites))); u2 = float(np.min(r.u_spin_sites)); bad.append(not (.01 < u2 and u < 1e4 and (g is None or g < .05))); out.append(f"J/U={J:.2f} {name}: U_sp {u2:.3g}, U_ch {u:.3g}, energy error {'not given' if g is None else f'{100*g:.3g} %'}, converged {r.converged}")
    return not any(bad), "two orbitals on one site; "+"; ".join(out)

@check("V33-8", "definition: the ordering temperature does not depend on the lower end of the search interval, and a tolerance that cannot be met is not reported as met")
def _():
    t, W, _, _, _ = _mod(); rng = _rng(8); w = W(t_z=rng.uniform(.8, 1.)); f = lambda lo, **k: t.find_tpsc_3d_ordering_temperature(w, U=4., nk=(6, 6, 6), kT_min=lo, kT_max=1.5, n_freq=12, **k)
    a, b = (f(x).kT_sdw_tpsc for x in (.1, .015)); bad = [not abs(a-b) < .01*a]; out = [f"T_SDW {a:.4f} with kT_min=0.1, {b:.4f} with 0.015"]
    for tol in (-1., float("nan"), 1e-20):
        try: c = f(.1, tol_kT=tol).bracket_converged
        except ValueError: c = "refused"
        bad.append(c is True); out.append(f"tol_kT={tol:g}: converged {c}")
    return not any(bad), "; ".join(out)

@check("V33-9", "definition: every site obeys its own ansatz and sum rules; symmetry: without spin-orbit coupling the spinor version equals the scalar one. An unconverged vertex gives no pairing eigenvalue")
def _():
    t, _, S, lay, R = _mod(); rng = _rng(9); tp = rng.uniform(.5, .8); T = rng.uniform(.25, .35); r = t.run_tpsc(lay(t=1., t_prime=0., t_perp=tp, n_layers=3), U=3., nk=6, kT=T, density=3., n_freq=24, compute_self_energy=False)
    bad = [not (r.converged and r.ansatz_residual < 1e-7 and r.pauli_sum_rule_residual < 1e-7)]; out = [f"three layers, half filling: U_sp {np.round(r.u_spin_sites, 4)}, residuals {r.pauli_sum_rule_residual:.1e}, {r.ansatz_residual:.1e}, converged {r.converged}"]
    w = lay(t=1., t_prime=-.1, t_perp=tp, n_layers=2); U = [rng.uniform(1.5, 2.5), 4.]; a = t.run_tpsc(w, U=U, nk=4, kT=T, density=1.8, n_freq=24, compute_self_energy=False); b = t.run_spinor_tpsc(S(w), U=U, nk=4, kT=T, density=1.8, n_freq=24)
    bad.append(not (b.converged and abs(a.u_spin_sites-b.u_spin_sites).max() < 1e-5 and abs(a.u_charge_sites-b.u_charge_sites).max() < 1e-3)); out.append(f"two layers, U=({U[0]:.2f}, 4): U_sp scalar {np.round(a.u_spin_sites, 4)}, spinor {np.round(b.u_spin_sites, 4)}, converged {b.converged}")
    if not b.converged:
        try: x = t.solve_spinor_tpsc_pairing_gap(b, n_eig=1).eigenvalues[0]; bad.append(True); out.append(f"pairing eigenvalue {x:.4f} from the unconverged vertex")
        except R: pass
    return not any(bad), "; ".join(out)

@check("V33-10", "definition: a model with hopping along z needs k_z points; the scalar version already refuses nk = 8 for it")
def _():
    t, W, S, _, R = _mod(); w = W(t_z=1.); out = []; bad = []
    for name, f in (("scalar (8, 8, 1)", lambda: t.run_tpsc(w, U=4., nk=(8, 8, 1), kT=.4, density=1., n_freq=16, compute_self_energy=False)), ("spinor 8", lambda: t.run_spinor_tpsc(S(w), U=4., nk=8, kT=.4, density=1., n_freq=16)), ("spinor (8, 8, 1)", lambda: t.run_spinor_tpsc(S(w), U=4., nk=(8, 8, 1), kT=.4, density=1., n_freq=16))):
        try: r = f(); bad.append(True); out.append(f"{name}: U_sp {r.u_spin_sites[0]:.3f}, converged {r.converged}")
        except (ValueError, R): bad.append(False); out.append(f"{name}: refused")
    return not any(bad), "cubic lattice, only k_z = 0; "+"; ".join(out)

@check("V33-11", "own calculation: chi0 by sums over all pairs of momenta, 1500 Matsubara frequencies and the analytic tail. converged = False or a refusal also passes")
def _():
    t, W, _, _, R = _mod(); rng = _rng(11); T, n = rng.uniform(.018, .025), rng.uniform(.8, .87); o = Own(band((6, 6), -.2), n, 4., T); right = np.array([o.us, o.uc]); out = []; bad = []
    for nf in (8, 32):
        try: r = t.run_tpsc(W(t_z=0., t_prime=-.2), U=4., nk=6, kT=T, density=n, n_freq=nf, compute_self_energy=False)
        except R: bad.append(False); out.append(f"n_freq={nf}: refused"); continue
        g = np.r_[r.u_spin_sites, r.u_charge_sites]; bad.append(bool(r.converged and not (abs(g/right-1) < .01).all())); out.append(f"n_freq={nf}: {np.round(g, 3)}, converged {r.converged}")
    return not any(bad), f"U_sp, U_ch at n={n:.3f}, T={T:.4f} (right {np.round(right, 3)}); "+"; ".join(out)

@check("V33-12", "operator identity of one orbital, for every axis: S_a^2 = (n - 2 n_up n_dn)/4, never above 1/4")
def _():
    t, W, S, _, _ = _mod(); rng = _rng(12); w = S(W(t_z=0., t_prime=-.2), ising_soc=rng.uniform(.2, .4), rashba_soc=.25); r = t.run_spinor_tpsc(w, U=3.5, nk=6, density=.85, kT=.25, n_freq=32, spin_exchange_anisotropy=(1., 1., rng.uniform(5, 9))); x = r.local_spin_sq_xyz[0]; right = (.85-2*r.double_occupancy_orbitals[0])/4
    return abs(x-right).max() < 1e-3, f"<S_x^2>, <S_y^2>, <S_z^2> = {np.round(x, 4)} (right {right:.4f} for each)"

@check("V33-13", "own dense gap matrix in the space of odd gaps, built from own chi0, U_sp and U_ch")
def _():
    t, W, _, _, _ = _mod(); rng = _rng(13); out = []; bad = []; n, U = rng.uniform(.8, .9), rng.uniform(3., 3.8)
    for nk in (6, 8):
        o = Own(band((nk, nk), -.2), n, U, .25, 400); right = gap_matrix(o.e, o.mu, .25, U*(1-.5*o.us*o.sp-.5*o.uc*o.ch), -1)[:4]; r = t.run_tpsc(W(t_z=0., t_prime=-.2), U=U, nk=nk, density=n, kT=.25, n_freq=64)
        got = t.solve_tpsc_pairing_gap(r, channel="triplet", vertex_mode="static", greens_mode="bare", n_eig=4).eigenvalues[:4]; bad.append(len(got) < 4 or not abs(got-right).max() < .02*right[0]); out.append(f"{nk}x{nk}: {np.round(got, 4)} (right {np.round(right, 4)})")
    return not any(bad), f"triplet, n={n:.3f}, U={U:.2f}; "+"; ".join(out)

@check("V33-14", "definition: without interaction there is no pairing; a refusal, zero eigenvalues or no eigenvalue, but no IndexError")
def _():
    t, W, _, _, R = _mod(); w = W(t_z=0., t_prime=-.15); r = t.run_tpsc(w, U=0., nk=6, kT=.25, density=.85, n_freq=16); out = []; bad = []
    for name, f in (("dynamic", lambda: t.solve_tpsc_pairing_gap(r).eigenvalues), ("static", lambda: t.solve_tpsc_pairing_gap(r, vertex_mode="static").eigenvalues), ("scan", lambda: np.asarray(t.scan_tpsc_temperature(w, U=0., nk=6, temperatures_kT=[.25], density=.85, n_freq=16)["leading_pairing_eigenvalue"], float))):
        try: x = f(); bad.append(bool(np.size(x)) and not np.nanmax(np.r_[0., abs(np.asarray(x))]) < 1e-9); out.append(f"{name}: {x}")
        except (R, ValueError): bad.append(False); out.append(f"{name}: refused")
        except IndexError as x: bad.append(True); out.append(f"{name}: IndexError")
    return not any(bad), "U = 0; "+"; ".join(out)

if __name__ == "__main__":
    want = set(sys.argv[1:]); nf = ns = 0
    for ident, ref, fn in CHECKS:
        if want and ident not in want: continue
        t0 = time.time()
        try: ok, msg = fn()
        except Exception as e: ok, msg = False, f"unexpected {type(e).__name__}: {str(e)[:140]}"
        ns += ok is None; nf += ok is not None and not ok
        print(f"{'SKIP' if ok is None else 'PASS' if ok else 'FAIL'} {ident:6s} {msg}   [{time.time()-t0:.1f} s]\n            ref: {ref}", flush=True)
    print(f"{nf} failed, {ns} not run"); sys.exit(bool(nf))
