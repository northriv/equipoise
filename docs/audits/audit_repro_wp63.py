#!/usr/bin/env python3
"""Acceptance checks of the series V41 (work package WP63, see AUDIT_HANDOFF_WP63.md), written against main 7a6e60b
(verification of 962aafb, the repairs of WP62).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp63.py [ID ...]
References: own exact diagonalisation of small spin and electron clusters, in the numbering of the user and without the removed sites,
and Kramers' theorem (time reversal and an odd number of electrons or spins 1/2).
AUDIT_SEED=<integer> (default 41) changes the inputs that are drawn at random; right code passes for every seed.
Every numerical comparison is made where the known wrong answers (a removed spin that stays, positions of another order, squeezed
positions) differ from the right one by at least 20 tolerances. A refusal passes if its reason is true.
After a repair run the check with at least three seeds, with and without the C++ extension.
Do not tune the code or this file to make a check pass.
"""
import os, sys, time, warnings
import numpy as np
SEED = int(os.environ.get("AUDIT_SEED", "41"))
CHECKS = []
warnings.simplefilter("ignore")
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco
def _rng(k): return np.random.default_rng([SEED, 4100+k])

KB = .08617333262   # meV/K
CHI = 6.02214076e23*(9.2740100783e-21)**2/1.380649e-16   # N_A mu_B^2/k_B in emu K/mol
R_GAS = 8.31446261815324
S3 = (np.array([[0, 1], [1, 0]], complex)/2, np.array([[0, -1j], [1j, 0]])/2, np.diag([.5, -.5]).astype(complex))
TOL = 1e-6   # relative: both sides are full diagonalisations in double precision

class Spins:
    """own exact diagonalisation. bonds = (i, j, 3 couplings) and fields (z, energy) use the numbers of the user; `gone` sites do not exist"""
    def __init__(self, n, bonds, gone=(), fields=None):
        self.kept = [i for i in range(n) if i not in gone]; self.n = m = len(self.kept); at = {s: k for k, s in enumerate(self.kept)}
        self.op = [[np.kron(np.kron(np.eye(2**k), s), np.eye(2**(m-1-k))) for s in S3] for k in range(m)]; H = np.zeros((2**m, 2**m), complex)
        for i, j, J in bonds:
            if i in at and j in at: H += sum(J[c]*self.op[at[i]][c]@self.op[at[j]][c] for c in range(3))
        for s, k in at.items(): H -= (0. if fields is None else fields[s])*self.op[k][2]
        self.E, self.U = np.linalg.eigh(H)
    def rho(self, T):
        w = np.exp(-(self.E-self.E[0])/KB/T) if T else (self.E-self.E[0] < 1e-9).astype(float); w /= w.sum(); return (self.U*w)@self.U.conj().T
    def mean(self, o, T): return complex(np.trace(self.rho(T)@o))
    def thermo(self, T):   # entropy per spin (units of R), chi_zz per spin (emu/mol, g = 2; S^z is conserved)
        w = np.exp(-(self.E-self.E[0])/KB/T); Z = w.sum(); w /= Z; M = 2*sum(o[2] for o in self.op)
        return float((np.log(Z)+w@(self.E-self.E[0])/KB/T)/self.n), float((self.mean(M@M, T)-self.mean(M, T)**2).real*CHI/T/self.n)
    def sq(self, q, pos, T, op="z", connected=False):   # <O^+ O>, O = N^(-1/2) sum_j exp(-i q r_j) S_j; pos: one row per kept spin
        A = sum(np.exp(-1j*np.dot(np.ravel(q), np.ravel(pos[k])))*(o[2] if op == "z" else o[0]-1j*o[1]) for k, o in enumerate(self.op))/self.n**.5
        return self.mean(A.conj().T@A, T).real-(abs(self.mean(A, T))**2 if connected else 0.)
    def corr(self, a, T):   # <S_j^z S_a^z> - <S_j^z> <S_a^z> for every kept spin j; a is a number of the user
        a = self.op[self.kept.index(a)][2]; return np.array([(self.mean(o[2]@a, T)-self.mean(o[2], T)*self.mean(a, T)).real for o in self.op])

def _sector_sq(d, q, T, op="z"):
    """the same <O^+ O> from the blocks of the package: its Hamiltonian, sectors, positions and momentum operator"""
    from equipoise.sectors import InterSectorOperator as I
    O = (I.u1_spin_z_q if op == "z" else I.u1_spin_lowering_q)(d, q); eig = [np.linalg.eigh(s.build_dense_h_meV()) for s in d.sectors]; e0 = min(e[0] for e, _u in eig); Z = sum(np.exp(-(e-e0)/KB/T).sum() for e, _u in eig)
    return sum(float(((np.abs(b.build_dense_block()@eig[b.src_index][1])**2).sum(0)*np.exp(-(eig[b.src_index][0]-e0)/KB/T)).sum()) for b in O.blocks)/Z
def _bonds(rng, n):
    """random connected graph with XXZ couplings"""
    p = rng.permutation(n); J = lambda: (lambda a, b: (a, a, b))(*rng.uniform(.5, 1.6, 2)); B = [(int(p[i]), int(p[i+1]), J()) for i in range(n-1)]; have = {frozenset(b[:2]) for b in B}
    while len(B) < n+1:
        i, j = (int(x) for x in rng.choice(n, 2, replace=False))
        if frozenset((i, j)) not in have: have.add(frozenset((i, j))); B.append((i, j, J()))
    return B
def _graph(n, bonds, pos, fields=None, **k):
    from equipoise import SpinModelSpec
    if fields is not None: k["metadata"] = {"local_fields": np.c_[np.zeros((n, 2)), fields].tolist()}
    return SpinModelSpec(family="custom_spin_lattice", n_sites=n, site_positions=np.asarray(pos).tolist(), custom_bonds=[(i, j, np.diag(J).tolist()) for i, j, J in bonds], **k)
def _reordered(rng, n, fields=True):
    """a graph that `optimize_1d_ordering` really reorders: spec, bonds, positions, fields, and the internal order (site of every internal row)"""
    for _k in range(200):
        b = _bonds(rng, n); pos = np.c_[np.arange(n), rng.uniform(0, .6, n)]; h = rng.uniform(-.8, .8, n) if fields else None; s = _graph(n, b, pos, h, optimize_1d_ordering=True); order = [int(x) for x in s.to_spin_graph().mps_to_orig]
        if sum(order[i] != i for i in range(n)) >= n-1: return s, b, pos, h, order
    raise RuntimeError("no graph found that is reordered")
def _refuses(e, *words):
    """a refusal that says what is not supported and claims nothing untrue"""
    return isinstance(e, (ValueError, NotImplementedError)) and "vacan" in str(e).lower() and not any(w in str(e).lower() for w in words)
def _compare(bad, n, what, got, want, wrong=()):
    """count the comparison if every known wrong value is at least 20 tolerances away; list it if it fails"""
    t = TOL*max(1., abs(want))
    if any(abs(w-want) < 20*t for w in wrong): return n
    if not abs(got-want) <= t: bad.append(f"{what} = {got:.4f}, right {want:.4f}")
    return n+1
def _report(bad, n, tail=""): return bool(n) and not bad, f"{len(bad)} of {n} values wrong"+(f"; {'; '.join(bad[:3])}" if bad else "")+tail

@check("V41-1", "own exact diagonalisation without the removed sites: entropy, susceptibility and <S(-q) S(q)> of a custom_spin_lattice with vacancies")
def _():
    from equipoise.sectors import SectorDecomposition as D, SectorResolvedThermalSolver as Z
    rng = _rng(1); bad = []; n = 0; refused = 0
    for nv in (1, 1, 2):
        N = 7; b = _bonds(rng, N); pos = np.c_[np.arange(N), rng.uniform(0, .6, N)]; h = rng.uniform(-.8, .8, N); gone = tuple(sorted(int(x) for x in rng.choice(N, nv, replace=False))); T = float(rng.uniform(3, 9)); q = rng.uniform(.5, 2.5, 2)
        try: d = D.from_spec(_graph(N, b, pos, h, vacancy_sites=gone))
        except Exception as e:
            if not _refuses(e): bad.append(f"{type(e).__name__}: {str(e)[:120]}")
            refused += 1; n += 1; continue
        own, left = Spins(N, b, gone, h), Spins(N, [x for x in b if not {x[0], x[1]} & set(gone)], (), [0. if i in gone else h[i] for i in range(N)])
        r = Z(d).solve([T]); want, wrong = own.thermo(T), left.thermo(T); P = pos[own.kept]
        n = _compare(bad, n, f"vacancies {gone}, {T:.1f} K: entropy per spin in R", float(r.entropy_J_per_mol_K[0])/R_GAS, want[0], wrong[:1]); n = _compare(bad, n, "chi_zz (emu/mol)", float(r.chi_kubo_tensor_emu_per_mol[0, 2, 2]), want[1], wrong[1:])
        n = _compare(bad, n, "S^z(q)", _sector_sq(d, q, T), own.sq(q, P, T)); n = _compare(bad, n, "S^-(q)", _sector_sq(d, q, T, "-"), own.sq(q, P, T, "-"))
    return _report(bad, n, f"; {refused} refused" if refused else "")

def _own_greens(n, hops, U, eps, site, T):
    """G_kk(i w_0), spin up, of an electron cluster with mu = 0: own Fock space, (up, down) of site k on the bits 2 k, 2 k + 1"""
    D = 4**n; I = np.arange(D); bit = lambda p: (I >> p) & 1
    def c(p):
        M = np.zeros((D, D)); s = I[bit(p) == 1]; M[s ^ (1 << p), s] = (-1.)**np.array([bin(int(x) & ((1 << p)-1)).count("1") for x in s]); return M
    H = np.diag(sum(U*bit(2*k)*bit(2*k+1)+eps[k]*(bit(2*k)+bit(2*k+1)) for k in range(n)).astype(float)); C = [c(p) for p in range(2*n)]
    for i, j, t in hops:
        for s in (0, 1): X = C[2*i+s].T@C[2*j+s]; H -= t*(X+X.T)
    E, V = np.linalg.eigh(H); w = np.exp(-(E-E[0])/KB/T); w /= w.sum(); m = (V.T@C[2*site]@V)**2; return complex((m*(w[:, None]+w[None, :])/(1j*np.pi*KB*T+E[:, None]-E[None, :])).sum())

@check("V41-2", "own exact diagonalisation in the numbers of the user: optimize_1d_ordering is bookkeeping, no result of SectorDecomposition may depend on it (S(q) of spins, Green's function of a chosen orbital)")
def _():
    from equipoise import SpinModelSpec
    from equipoise.sectors import SectorDecomposition as D, SectorResolvedThermalSolver as Z
    rng = _rng(2); bad = []; n = 0
    for _k in range(3):
        s, b, pos, h, order = _reordered(rng, 6); own = Spins(6, b, (), h); T = float(rng.uniform(3, 9)); d = D.from_spec(s)
        for op in "z-": q = rng.uniform(.5, 2.5, 2); n = _compare(bad, n, f"internal order {order}: S^{op}(q)", _sector_sq(d, q, T, op), own.sq(q, pos, T, op), [own.sq(q, pos[np.argsort(order)], T, op)])
    n_spin = n; N = 4
    while n < n_spin+4:
        p = rng.permutation(N); hops = [(int(p[i]), int(p[i+1]), float(rng.uniform(.6, 1.5))) for i in range(N-1)]; eps = np.zeros(N)
        s = SpinModelSpec(family="custom_fermion_lattice", n_sites=N, custom_hoppings=hops, U=3., n_up=2, n_down=2, optimize_1d_ordering=True); order = [int(x) for x in s.to_fermion_graph().mps_to_orig]; k = int(rng.integers(N)); T = 12.
        if order[k] == k: continue
        G = [_own_greens(N, hops, 3., eps, j, T) for j in (k, order[k])]
        if abs(G[0]-G[1]) < 20*TOL: continue
        g = complex(np.ravel(Z(D.from_spec(s)).solve_fermionic_greens([T], orbitals=[k], n_matsubara=1).greens_matsubara)[0]); n += 1
        if abs(g-G[0]) > TOL: bad.append(f"internal order {order}: G of orbital {k} is that of orbital {order[k]}" if abs(g-G[1]) < TOL else f"G of orbital {k} = {g:.5f}, right {G[0]:.5f}")
    return _report(bad, n)

@check("V41-3", "own exact diagonalisation: next to a vacancy in a chain every spin keeps its own position (ring, and open chain in a field)")
def _():
    from equipoise import SpinModelSpec
    from equipoise.sectors import SectorDecomposition as D
    rng = _rng(3); bad = []; n = 0
    for N, nv, hz in ((7, 1, 0.), (6, 1, 0.), (8, 2, 0.), (6, 1, .8)):   # with a field: an open chain, whose parts see each other only through the mean values
        gone = tuple(sorted(int(x) for x in rng.choice(np.arange(1, N-1), nv, replace=False))); J = (lambda a, b: (a, a, b))(*np.round(rng.uniform(.5, 1.6, 2), 3)); T = float(rng.uniform(3, 9)); own = Spins(N, [(i, (i+1) % N, J) for i in range(N-(hz > 0))], gone, np.full(N, hz)); name = "open chain" if hz else "ring"
        try: d = D.from_spec(SpinModelSpec(family="heisenberg_xyz_chain", n_sites=N, Jx=J[0], Jy=J[1], Jz=J[2], bc_x="open" if hz else "periodic", vacancy_sites=gone, **(dict(hz=hz) if hz else {})))
        except Exception as e:
            if not _refuses(e, "free spin"): bad.append(f"{type(e).__name__}: {str(e)[:120]}")
            n += 1; continue
        for q in (2*np.pi*int(rng.integers(1, N//2+1))/N, float(rng.uniform(.4, 2.8))):
            for op in "z-": n = _compare(bad, n, f"{name} of {N}, vacancies {gone}: S^{op}(q = {q:.3f})", _sector_sq(d, q, T, op), own.sq(q, own.kept, T, op), [own.sq(q, range(own.n), T, op)])
    return _report(bad, n)

def _dyn(s, q, T, **k):
    from equipoise.symmetry import SymmetryReducedSolver
    return SymmetryReducedSolver(s, **k).solve_dynamical_correlations([T], q_vectors=[q], omegas_meV=np.linspace(-6, 6, 7), t_max_meV_inv=.02, dt_meV_inv=.02, observable="spin")

@check("V41-4", "own exact diagonalisation: S(q) of SymmetryReducedSolver (without the product of the mean values) may not depend on optimize_1d_ordering")
def _():
    rng = _rng(4); bad = []; n = 0
    for _k in range(3):
        s, b, pos, h, order = _reordered(rng, 6, _k != 1); own = Spins(6, b, (), h); T = float(rng.uniform(3, 9))
        for q in rng.uniform(.5, 2.5, (2, 2)):
            z = np.asarray(_dyn(s, q.tolist(), T).wightman_tensor_qt)[0, 2, 2, 0, 0].real; n = _compare(bad, n, f"internal order {order}: S^z(q)", float(z), own.sq(q, pos, T, connected=True), [own.sq(q, pos[np.argsort(order)], T, connected=True)])
    return _report(bad, n)

@check("V41-5", "Kramers' theorem for the spins that are left: without a field, degeneracy is guaranteed exactly when their number is odd")
def _():
    import equipoise as eq
    from equipoise import SpinModelSpec
    rng = _rng(5); bad = []; n = 0; L = []
    for N in (5, 6, 7):
        b = _bonds(rng, N)
        for nv in (0, 1, 2): L.append((f"custom_spin_lattice, {N} sites", N, nv, lambda g, N=N, b=b: _graph(N, b, np.c_[np.arange(N)], vacancy_sites=g)))
    for fam, kw, N in (("triangular_2d", dict(l1=3, l2=2), 6), ("triangular_2d", dict(l1=3, l2=3), 9), ("kagome_2d", dict(l1=2, l2=1), 6), ("shastry_sutherland_2d", dict(l1=2, l2=1), 8), ("jkgamma_j3", dict(l1=2, l2=2, K=0.), 8)):
        for nv in (0, 1, 2): L.append((f"{fam}, {N} sites", N, nv, lambda g, fam=fam, kw=kw: SpinModelSpec(family=fam, J=1., bc_x="open", bc_y="open", vacancy_sites=g, **kw)))
    for N in (6, 7): L += [(f"chain, {N} sites", N, nv, lambda g, N=N: SpinModelSpec(family="heisenberg_xyz_chain", n_sites=N, J=1., vacancy_sites=g)) for nv in (0, 1)]
    for name, N, nv, make in L:
        g = tuple(sorted(int(x) for x in rng.choice(N, nv, replace=False))); s = eq.analyze_model(make(g))["symmetries"]; n += 1
        if not s["time_reversal_invariant"] or bool(s["kramers_degeneracy_guaranteed"]) != ((N-nv) % 2 == 1): bad.append(f"{name}, vacancies {g}: {N-nv} spins, but the answer is {s['kramers_degeneracy_guaranteed']}")
    # the theorem itself, on own levels: an odd number of spins has only even multiplets, an even number has a single level here
    pairs = lambda E: np.allclose(E[::2], E[1::2], atol=1e-9); n += 1
    if not pairs(Spins(5, _bonds(rng, 5)).E) or pairs(Spins(4, _bonds(rng, 4)).E): bad.append("own levels contradict the theorem")
    return _report(bad, n)

def _electrons(n, hops, U, hz, ne):
    """own levels of `ne` electrons (spin 1/2) on n sites"""
    D = 4**n; I = np.array([x for x in range(D) if bin(x).count("1") == ne]); at = {int(x): k for k, x in enumerate(I)}; bit = lambda p: (I >> p) & 1; H = np.diag(sum(U*bit(2*k)*bit(2*k+1)-.5*hz*(bit(2*k)-bit(2*k+1)) for k in range(n)).astype(float))
    for i, j, t in hops:
        for s in (0, 1):
            for a, c in ((2*i+s, 2*j+s), (2*j+s, 2*i+s)):
                for k, x in enumerate(I.tolist()):
                    if x >> c & 1 and not x >> a & 1:
                        y = x ^ (1 << c); sg = bin(x & ((1 << c)-1)).count("1")+bin(y & ((1 << a)-1)).count("1"); H[at[y | 1 << a], k] -= t*(-1)**sg
    return np.linalg.eigvalsh(H)

@check("V41-6", "electrons: own levels of all states with the given electron number, and Kramers' theorem. Without a field, spin rotations and time reversal are symmetries; without spin there are no Kramers pairs")
def _():
    import equipoise as eq
    from equipoise import SpinModelSpec
    rng = _rng(6); bad = []; n = 0; ask = lambda s: (lambda y: (bool(y["su2_spin_rotation_conserved"]), bool(y["time_reversal_invariant"]), bool(y["kramers_degeneracy_guaranteed"])))(eq.analyze_model(s)["symmetries"]); text = lambda v: "SU(2) %s, time reversal %s, Kramers %s" % v
    t = float(rng.uniform(.6, 1.5)); U = float(rng.uniform(2, 6)); hz = float(rng.uniform(.2, .6)); chain = lambda N: [(i, i+1, t) for i in range(N-1)]; p = rng.permutation(4); graph = [(int(p[i]), int(p[i+1]), float(rng.uniform(.6, 1.5))) for i in range(3)]
    for up, dn in ((2, 1), (2, 2)):
        for h in (0., hz):
            fill = dict(n_up=up, n_down=dn, U=U, **(dict(hz=h) if h else {}))
            for name, hops, s in (("hubbard_1d", chain(4), dict(n_sites=4, t=t)), ("hubbard_2d", [(0, 1, t), (0, 2, t), (1, 3, t), (2, 3, t)], dict(l1=2, l2=2, t=t, boundary="open")), ("custom_fermion_lattice", graph, dict(n_sites=4, custom_hoppings=graph))):
                E = _electrons(4, hops, U, h, up+dn); pairs = len(E) % 2 == 0 and np.allclose(E[::2], E[1::2], atol=1e-9); want = (not h, not h, not h and (up+dn) % 2 == 1); got = ask(SpinModelSpec(family=name, **s, **fill)); n += 1
                if want[2] != pairs: bad.append(f"own levels of {name} contradict the theorem")
                if got != want: bad.append(f"{name}, {up+dn} electrons, field {h:.2f}: {text(got)}; right: {text(want)}")
    for N in (4, 5):
        n += 1; got = ask(SpinModelSpec(family="tv_chain_1d", n_sites=N, t=1., V=1., n_elec=2))[1:]
        if got != (True, False): bad.append(f"tv_chain_1d, {N} sites, electrons without spin: time reversal {got[0]}, Kramers {got[1]}; right: True, False")
    got = ask(SpinModelSpec(family="anderson_impurity_1d", n_sites=4, t=1., U=U, n_up=2, n_down=1)); n += 1
    if got != (True, True, True): bad.append(f"anderson_impurity_1d, 3 electrons: {text(got)}; right: {text((True,)*3)}")
    return _report(bad, n)

def _honeycomb(l1, l2, K, J, ring):
    """own cluster: A(r) = 2 (r1 l2 + r2), B(r) = A(r) + 1; z bond in the cell, x bond to B(r + a1), y bond to B(r + a2)"""
    A = lambda a, b: 2*((a % l1)*l2+b % l2); B = []; a1, a2 = np.array([-.75**.5, -1.5]), np.array([.75**.5, -1.5]); pos = np.zeros((2*l1*l2, 2))   # neighbours at distance 1, as in all solvers
    for a in range(l1):
        for b in range(l2):
            pos[A(a, b)] = a*a1+b*a2; pos[A(a, b)+1] = a*a1+b*a2-(a1+a2)/3
            for c, (x, y) in enumerate(((a+1, b), (a, b+1), (a, b))):
                if ring or (x < l1 and y < l2): v = [J]*3; v[c] += K[c]; B.append((A(a, b), A(x, y)+1, v))
    return B, pos

@check("V41-7", "own exact diagonalisation of honeycomb clusters without the removed sites; a refusal passes if its reason is true")
def _():
    from equipoise import SpinModelSpec
    from equipoise.sectors import SectorDecomposition as D, SectorResolvedThermalSolver as Z
    rng = _rng(7); bad = []; n = refused = 0; wrong_names = ("free spin",)
    for fam in ("kitaev_honeycomb", "kitaev_heisenberg", "jkgamma_j3"):
        for l1, l2, bc in ((2, 2, "open"), (2, 2, "periodic"), (3, 2, "open"), (2, 2, "periodic")):
            g = (int(rng.integers(2*l1*l2)),) if l1*l2 == 4 else tuple(sorted(int(x) for x in rng.choice(12, 4, replace=False))); T = float(rng.uniform(3, 9)); kit = fam == "kitaev_honeycomb"; K = np.round(rng.uniform(.5, 1.6, 3), 3) if kit else np.zeros(3); J = 0. if kit else round(float(rng.uniform(.5, 1.6)), 3)
            s = SpinModelSpec(family=fam, l1=l1, l2=l2, bc_x=bc, bc_y=bc, vacancy_sites=g, **(dict(Kx=K[0], Ky=K[1], Kz=K[2]) if kit else dict(K=0., J=J))); name = f"{fam} {l1} x {l2} {bc}, vacancies {g}"; bonds, pos = _honeycomb(l1, l2, K, J, bc == "periodic")
            try: d = D.from_spec(s)
            except Exception as e:
                m = str(e).lower(); fine = _refuses(e, *wrong_names) or (kit and isinstance(e, ValueError) and "plaquette" in m); refused += 1; n += 1   # no hexagon is left: there are no fluxes to sort by
                if not fine: bad.append(f"{name}: {type(e).__name__}: {str(e)[:150]}")
                continue
            own = Spins(2*l1*l2, bonds, g); n = _compare(bad, n, f"{name}: entropy per spin in R", float(Z(d).solve([T], compute_susceptibility=False).entropy_J_per_mol_K[0])/R_GAS, own.thermo(T)[0]); P = pos[own.kept]; n += 1
            if d.site_positions.shape != P.shape or np.abs(d.site_positions-P).max() > 1e-9: bad.append(f"{name}: positions of the spins")
            if not kit: q = rng.uniform(.5, 2.5, 2); n = _compare(bad, n, f"{name}: S^z(q)", _sector_sq(d, q, T), own.sq(q, P, T))
    return _report(bad, n, f"; {refused} refused")

@check("V41-8", "own exact diagonalisation: source_sites in the result of SymmetryReducedSolver counts the sites of the full lattice, as in the other dynamics functions")
def _():
    from equipoise import SpinModelSpec
    rng = _rng(8); bad = []; n = 0
    for k in range(3):
        N = 6; T = float(rng.uniform(3, 9)); b = [(i, (i+1) % N, (1., 1., 1.)) for i in range(N)] if k == 0 else _bonds(rng, N); h = None if k == 0 else rng.uniform(-.8, .8, N); g = (int(rng.integers(N-2)),); pos = np.c_[np.arange(N)]; own = Spins(N, b, g, h)
        r = _dyn(SpinModelSpec(family="heisenberg_xyz_chain", n_sites=N, J=1., bc_x="periodic", vacancy_sites=g) if k == 0 else _graph(N, b, pos, h, vacancy_sites=g), [1.], T); C = np.asarray(r.wightman_tensor_spacetime)[0, 2, 2, :, 0].real; src = [int(x) for x in r.source_sites]; n += 1
        if any(a not in own.kept for a in src): bad.append(f"vacancy {g}: source_sites = {src} names the vacancy, sites that are left: {own.kept}")
        elif C.shape != (len(src), own.n) or max(np.abs(C[i]-own.corr(a, T)).max() for i, a in enumerate(src)) > TOL: bad.append(f"vacancy {g}: rows do not belong to source_sites = {src}")
    return _report(bad, n)

@check("V41-9", "own exact diagonalisation: arrays with one entry per site are in the order of the user, or the result names the site of every entry (a list of all sites besides source_sites)")
def _():
    from equipoise.mps_dynamics import run_zero_t_mps_dynamical_structure_factor as zero
    from equipoise.thermo_dynamics import run_finite_t_spin_dynamics as warm
    from equipoise.tpq import run_tpq_dynamical_correlations as tpq
    rng = _rng(9); bad = []; n = 0; N = 6; w = np.linspace(-8, 8, 9); t = dict(t_max_meV_inv=.02, dt_meV_inv=.02)
    def orders(r):   # the order of the user, and every list of all sites that the result names
        out = [list(range(N))]
        for box in (vars(r), getattr(r, "audit", None) or {}):
            for k, v in box.items():
                if k.startswith("_") or k == "source_sites" or not isinstance(v, (list, tuple, np.ndarray)): continue
                try: v = [int(x) for x in v] if len(v) == N and all(float(x) == int(x) for x in v) else []
                except (TypeError, ValueError, OverflowError): continue
                if sorted(v) == list(range(N)): out.append(v)
        return out
    def judge(name, r, got, want, tol):
        nonlocal n; n += 1; miss = min(float(np.abs(np.asarray(got)-want[o]).max()) for o in orders(r))
        if miss > tol: bad.append(f"{name}: entries are off by {miss:.3f} in the order of the user, and no other order is named")
    while n < 4:
        s, b, pos, h, order = _reordered(rng, N); own = Spins(N, b, (), h); a = int(rng.integers(N)); T = float(rng.uniform(3, 9)); q = [[.9, .7]]
        m0 = np.array([own.mean(o[2], 0).real for o in own.op]); c0, cT = own.corr(a, 0), own.corr(a, T)
        if own.E[1]-own.E[0] < .1 or min(np.abs(x-x[order]).max() for x in (m0, c0, cT)) < .05: continue   # degenerate ground state, or the orders look alike
        r = zero(s, q_vectors=q, omegas_meV=w, method="exact_lanczos_ed"); judge("T = 0 exact, audit['site_spin_expectation']", r, np.asarray(r.audit["site_spin_expectation"])[:, 2], m0, 1e-5)
        r = zero(s, q_vectors=q, omegas_meV=w, method="tdvp2", source_sites=[a], **t); judge("T = 0 tdvp2, spacetime_correlator", r, np.asarray(r.spacetime_correlator)[2, 2, 0, 0].real, c0, 5e-3)
        r = warm(s, [T], q_vectors=q, omegas_meV=w, method="exact_lehmann", source_sites=[a], observable="spin", **t); judge("T > 0 exact, wightman_tensor_spacetime", r, np.asarray(r.wightman_tensor_spacetime)[0, 2, 2, 0, 0].real, cT, 1e-5)
        r = tpq(s, [T], q_vectors=q, omegas_meV=w, source_sites=[a], observable="spin", n_samples=2, **t); n += 1
        if len(orders(r)) < 2: bad.append("TPQ: the result does not name the order of the columns")
    return _report(bad, n)

def main():
    want = [a for a in sys.argv[1:] if not a.startswith("-")]; bad = skipped = 0; unknown = set(want)-{c[0] for c in CHECKS}
    if unknown: print(f"unknown ID: {', '.join(sorted(unknown))}"); return 2
    for ident, ref, fn in CHECKS:
        if want and ident not in want: continue
        t0 = time.time()
        try: ok, msg = fn()
        except Exception as e: ok, msg = False, f"{type(e).__name__}: {str(e)[:300]}"
        ok = None if ok is None else bool(ok); bad += ok is False; skipped += ok is None   # bool(): a NumPy False is not the object False
        print(f"{'SKIP' if ok is None else 'PASS' if ok else 'FAIL'} {ident}  {msg}   [{time.time()-t0:.1f} s]\n            ref: {ref}", flush=True)
    print(f"{bad} failed, {skipped} not run"); return 1 if bad else 0
if __name__ == "__main__": sys.exit(main())
