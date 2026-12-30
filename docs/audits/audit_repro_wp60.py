#!/usr/bin/env python3
"""Acceptance checks of the series V38 (work package WP60, see AUDIT_HANDOFF_WP60.md), written against main aec440c
(verification of the repairs of WP59, commit e9bdba4).

Run from the repository root:  PYTHONPATH=src:cpp python docs/audits/audit_repro_wp60.py [ID ...]
References: own exact diagonalisation of the 32 spins of the 2x2x2 hyperhoneycomb cluster (the 17 conserved loop operators
are removed by an own Clifford transformation, 2^15 states are left), isolated dimers with a known energy, and the rule that
an input is used, refused or named.
AUDIT_SEED=<integer> (default 38) changes the inputs that are drawn at random; right code passes for every seed.
After a repair run the check with at least three seeds, with and without the C++ extension.
Do not tune the code or this file to make a check pass.
"""
import os, subprocess, sys, tempfile, time, warnings
import numpy as np
SEED = int(os.environ.get("AUDIT_SEED", "38"))
CHECKS = []
warnings.simplefilter("ignore")
def check(ident, ref):
    def deco(fn): CHECKS.append((ident, ref, fn)); return fn
    return deco
def _rng(k): return np.random.default_rng([SEED, 3800+k])
HH = dict(family="hyperhoneycomb_3d", l1=2, l2=2, l3=2)

def _spec(**kw):
    from equipoise import SpinModelSpec as S
    with warnings.catch_warnings(record=True) as rec: warnings.simplefilter("always"); s = S(**kw)
    return s, " ".join(str(x.message) for x in rec)

def _terms(spec):
    """[(weight, [(spin, axis), ...])] of the Hamiltonian that the package builds, in Pauli matrices"""
    from equipoise.lab import build_pauli_hamiltonian
    t = build_pauli_hamiltonian(spec)[0]; n = t.num_qubits
    return n, [(float(w)*(1-2*int(g)), [(q, "y" if x[q] and z[q] else "x" if x[q] else "z") for q in range(n) if x[q] or z[q]]) for w, x, z, g in zip(t.weights, t.x_bits, t.z_bits, t.signs)]

# ---- own exact diagonalisation in one flux sector: rows i^p prod_q X^x Z^z, conjugated with H, S and CNOT ----
def _gates(X, Z, P, seq):
    for g in seq:
        q = g[1]
        if g[0] == "H": P[:] = (P+2*X[:, q]*Z[:, q])%4; X[:, q], Z[:, q] = Z[:, q].copy(), X[:, q].copy()
        elif g[0] == "S": P[:] = (P+X[:, q])%4; Z[:, q] ^= X[:, q]
        else: X[:, g[2]] ^= X[:, q]; Z[:, q] ^= Z[:, g[2]]
def _row(ops, n):
    x, z = np.zeros(n, int), np.zeros(n, int)
    for q, a in ops: x[q] = a in "xy"; z[q] = a in "yz"
    return x, z, sum(a == "y" for _, a in ops)%4
def _mul(a, b): return a[0]^b[0], a[1]^b[1], (a[2]+b[2]+2*int(a[1]@b[0]))%4

class Sectors:
    """Kitaev couplings and three-spin terms on a bipartite graph with one x, y and z bond per spin"""
    def __init__(self, n, terms):
        self.n, self.terms = n, terms; two = [(o[0][0], o[1][0], o[0][1], -w) for w, o in terms if len(o) == 2]; self.nb = {q: {} for q in range(n)}
        for a, b, c, _ in two: self.nb[a][c] = b; self.nb[b][c] = a
        par, order = {0: None}, [0]
        for v in order:
            for w in self.nb[v].values():
                if w not in par: par[w] = v; order.append(w)
        depth = {0: 0}
        for v in order[1:]: depth[v] = depth[par[v]]+1
        self.bonds = [(a, b, c, j) if depth[a]%2 == 0 else (b, a, c, j) for a, b, c, j in two]; self.kappa = {tuple(sorted(o)): -w for w, o in terms if len(o) == 3}
        self.tree = [i for i, (a, b, _, _) in enumerate(self.bonds) if par[a] == b or par[b] == a]; self.free = [i for i in range(len(two)) if i not in self.tree]
        up = lambda v: [v] if par[v] is None else [v]+up(par[v]); self.loops = []
        for i in self.free:
            p, q = up(self.bonds[i][0]), up(self.bonds[i][1])
            while len(p) > 1 and len(q) > 1 and p[-2] == q[-2]: p.pop(); q.pop()
            self.loops.append(p+q[-2::-1])
        col = {frozenset((a, b)): c for a, b, c, _ in self.bonds}; gen = []
        for lp in self.loops:
            g = (np.zeros(n, int), np.zeros(n, int), 0)
            for a, b in zip(lp, lp[1:]+lp[:1]): g = _mul(g, _mul(_row([(a, col[frozenset((a, b))])], n), _row([(b, col[frozenset((a, b))])], n)))
            gen.append(g)
        rows = [_row(o, n) for _, o in terms]
        assert not any((int(a[0]@b[1])+int(a[1]@b[0]))%2 for a in gen for b in gen+rows), "a loop operator is not conserved"
        X, Z, P = (np.array([g[k] for g in gen]) for k in range(3)); self.seq = []; self.piv = []
        def do(*s): _gates(X, Z, P, s); self.seq.extend(s)
        for r in range(len(gen)):
            fr = [q for q in range(n) if q not in self.piv]; q0 = next(q for q in fr if X[r, q] or Z[r, q])
            for q in fr:
                if X[r, q]: do(*([("S", q)] if Z[r, q] else []), ("H", q))
            for q in fr:
                if q != q0 and Z[r, q]: do(("C", q, q0))
            self.piv.append(q0)
        self.gZ, self.gP = Z, P
    def matrices(self, U):
        """Majorana matrices for gauge fields U (rows: one sign per bond, oriented from the even to the odd sublattice)"""
        A = np.zeros((len(U), self.n, self.n)); u = {}
        for i, (a, b, c, j) in enumerate(self.bonds): A[:, a, b] += j*U[:, i]; A[:, b, a] -= j*U[:, i]; u[a, c] = U[:, i]; u[b, c] = -U[:, i]
        for ops, k in self.kappa.items():
            mid = next(q for q, _ in ops if all(o == q or o in self.nb[q].values() for o, _ in ops)); (i, a), (l, b) = [o for o in ops if o[0] != mid]
            if (a, b) in (("y", "x"), ("z", "y"), ("x", "z")): (i, a), (l, b) = (l, b), (i, a)
            A[:, i, l] += k*u[mid, a]*u[mid, b]; A[:, l, i] -= k*u[mid, a]*u[mid, b]
        return A
    def vacua(self):
        """energies of the Majorana vacua of all flux sectors (lower bounds of the spin energies), and the gauge fields"""
        m = len(self.free); E = np.empty(1 << m); half = [q for q in range(self.n) if q in {a for a, *_ in self.bonds}]; rest = [q for q in range(self.n) if q not in half]
        for c in range(0, 1 << m, 4096):
            A = self.matrices(self.gauge(np.arange(c, c+4096))); E[c:c+4096] = -np.linalg.svd(A[:, half][:, :, rest], compute_uv=False).sum(1) if not self.kappa else -np.linalg.svd(A, compute_uv=False).sum(1)/2
        return E
    def gauge(self, k):
        U = np.ones((len(k), len(self.bonds))); U[:, self.free] = 1-2.*((k[:, None] >> np.arange(len(self.free)))&1); return U
    def ed(self, u):
        """lowest energy of the spins in the flux sector of the gauge field u (Lanczos)"""
        o = {}
        for (a, b, _, _), v in zip(self.bonds, u): o[a, b] = v; o[b, a] = -v
        val = [(-1)**(len(lp)//2)*np.prod([o[a, b] for a, b in zip(lp, lp[1:]+lp[:1])]) for lp in self.loops]
        X, Z, P = (np.array([_row(t, self.n)[k] for _, t in self.terms]) for k in range(3)); _gates(X, Z, P, self.seq); assert not X[:, self.piv].any(); z = {}
        for r, q in enumerate(self.piv): z[q] = val[r]*(1 if self.gP[r] == 0 else -1)*np.prod([z[p] for p in self.piv[:r] if self.gZ[r, p]])
        C = np.array([w for w, _ in self.terms])
        for q in self.piv: C = C*np.where(Z[:, q] == 1, z[q], 1)
        keep = [q for q in range(self.n) if q not in self.piv]; m = len(keep); bit = 1 << np.arange(m); x, zz = X[:, keep]@bit, Z[:, keep]@bit; idx = np.arange(1 << m); T = []
        for f in np.unique(x):
            d = np.zeros(1 << m, complex)
            for k in np.where(x == f)[0]: d += C[k]*1j**int(P[k])*(1-2.*_parity(idx&zz[k]))
            T.append((idx^f, d))
        g = np.random.default_rng(0); v = g.normal(size=1 << m)+1j*g.normal(size=1 << m); Q = [v/np.linalg.norm(v)]; a, b, old = [], [], np.inf
        for k in range(300):
            w = np.zeros(1 << m, complex)
            for t, d in T: w[t] += d*Q[-1]
            a.append(np.vdot(Q[-1], w).real); B = np.array(Q); w -= (B.conj()@w)@B; w -= (B.conj()@w)@B; r = np.linalg.norm(w); e = np.linalg.eigvalsh(np.diag(a)+np.diag(b, 1)+np.diag(b, -1))[0]
            if r < 1e-10 or (k > 30 and abs(e-old) < 1e-12): break
            old = e; b.append(r); Q.append(w/r)
        return e
    def ground(self):
        """lowest energy of the spins over all flux sectors: a sector whose vacuum is above the best energy cannot be lower"""
        E = self.vacua(); best = np.inf
        for k in np.argsort(E):
            if E[k] >= best-1e-8: return best
            best = min(best, self.ed(self.gauge(np.array([k]))[0]))
def _parity(v):
    v = v.copy()
    for s in (16, 8, 4, 2, 1): v ^= v >> s
    return v&1

@check("V38-1", "own exact diagonalisation of the 32 spins, lowest over all 2^17 flux sectors")
def _():
    from equipoise import run_experiment
    rng = _rng(1); out = []; ok = True
    for kap in (0., float(rng.uniform(.08, .2))):
        K = dict(zip(("Kx", "Ky", "Kz"), np.round(rng.uniform(.7, 1.4, 3), 3).tolist())); s, _w = _spec(**HH, **K, kappa=kap); o = run_experiment(s, solver="free_majorana")["observables"]; e = float(o["energy"])
        ref = Sectors(*_terms(s)).ground(); ok &= abs(e-ref) < 1e-7*abs(ref); out.append(f"K = {tuple(K.values())}, kappa = {kap:.3f}: {e:.6f}, ground state {ref:.6f} ({100*(e-ref)/abs(ref):+.2f} %)")
    return ok, "; ".join(out)

@check("V38-2", "isolated dimers: energy -|Kz|/4 per bond, minus the bonds of the removed spins")
def _():
    from equipoise.mps_dynamics import run_zero_t_mps_dynamical_structure_factor
    from equipoise.rixs_raman import compute_rixs_spectrum
    rng = _rng(2); kz = round(float(rng.uniform(.6, 1.6)*rng.choice([-1, 1])), 3); vac = tuple(sorted(int(v) for v in rng.choice(32, 2, replace=False))); K = dict(Kx=0., Ky=0., Kz=kz); light = dict(chi_gs=4, chi_dyn=4, gs_sweeps=2, gs_trials=1)
    full, _w = _spec(**HH, **K); s, _w = _spec(**HH, **K, vacancy_sites=vac); left = sum(not any(q in vac for q, _ in o) for _, o in _terms(full)[1]); ref = -left*abs(kz)/4
    n, t = _terms(s); d = run_zero_t_mps_dynamical_structure_factor(s, q_vectors=[[0., 0., 0.]], omegas_meV=[0., 1.], method="tdvp2", t_max_meV_inv=.2, dt_meV_inv=.1, eta_broadening_meV=20., source_sites=[0], **light)
    x = compute_rixs_spectrum(s, q_vectors=[[.9, .1, .2]], omega_loss_meV=[0., 1.], n_cheb=8, **light); got = {"dynamics": float(d.ground_energy_meV), "RIXS": float(x.ground_energy_meV)}
    return n == 30 and len(t) == left and all(abs(v-ref) < 1e-5 for v in got.values()), f"Kz = {kz}, vacant sites {vac}: {n} spins (30), {len(t)} bonds ({left}); energy " + ", ".join(f"{k} {v:.4f}" for k, v in got.items()) + f", exact {ref:.4f}"

@check("V38-3", "rule: the warning filters belong to the user; a repeated warning is shown once per cell")
def _():
    from equipoise.notebook_kernel import EmbeddedLabKernel
    v = [round(float(x), 3) for x in _rng(3).uniform(.3, .9, 3)]; make = lambda x: f"SpinModelSpec(family='hubbard_1d', n_sites=4, J={x})"; bad = []
    with tempfile.TemporaryDirectory() as d, warnings.catch_warnings():
        warnings.simplefilter("default"); k = EmbeddedLabKernel(workspace_dir=d); run = k.execute_code; seen = lambda r, x: str(r.get("stderr")).count(f"J={x}")
        n = [seen(run(make(v[0])), v[0]) for _ in range(2)]; many = seen(run(f"for i in range(50): {make(v[1])}"), v[1])
        if n != [1, 1]: bad.append(f"the same warning in two cells is shown {n} times")
        if many != 1: bad.append(f"50 equal warnings of one cell are shown {many} times")
        before = list(warnings.filters); k.execute_code_async("import time\ntime.sleep(.4)\n1"); run("import time; time.sleep(1.); 2"); time.sleep(.2)
        if list(warnings.filters) != before: bad.append("a job that ends while a cell runs changes the filters of the process")
        warnings.filters[:] = before; run("import warnings; warnings.simplefilter('error', RuntimeWarning)")
        if run("import numpy as np; np.float64(1.)/np.float64(0.)")["ok"]: bad.append("a filter that turns warnings into errors is lost in the next cell")
        run("import warnings; warnings.filterwarnings('ignore')")
        if seen(run(make(v[2])), v[2]): bad.append("a warning that the user has switched off comes back in the next cell")
    return not bad, "; ".join(bad) or "filters kept, repeated warnings shown once per cell"

@check("V38-4", "rule: as on kitaev_honeycomb, the two-spin scattering operator is refused when kappa is not 0")
def _():
    from equipoise.lab import SolverRefusalError
    from equipoise.rixs_raman import compute_magnetic_raman, compute_rixs_spectrum
    kap = round(float(_rng(4).uniform(.05, .3)), 3); s, _w = _spec(**HH, K=1.2, kappa=kap); light = dict(chi_gs=4, chi_dyn=4, gs_sweeps=1, gs_trials=1, n_cheb=8); out = {}
    for nm, f in (("Raman", lambda: compute_magnetic_raman(s, omegas_meV=[0., 1.], **light)), ("RIXS", lambda: compute_rixs_spectrum(s, q_vectors=[[.9, .1, .2]], omega_loss_meV=[0., 1.], **light))):
        try: f(); out[nm] = "gives a spectrum"
        except SolverRefusalError: out[nm] = "refused"
    return set(out.values()) == {"refused"}, f"kappa = {kap}: {out}"

@check("V38-5", "rule: an input that is said to be ignored must not make the solvers refuse")
def _():
    from equipoise import run_experiment
    x = round(float(_rng(5).uniform(.2, .9)), 3); bad = []
    for f, k in (("kitaev_honeycomb", dict(l1=2, l2=2, K=1.2)), ("hyperhoneycomb_3d", dict(l1=2, l2=2, l3=2, K=1.2))):
        for p in ("J", "J_dimer"):
            try: s, said = _spec(family=f, **k, **{p: x})
            except ValueError: continue                 # refused at once: clear
            try: run_experiment(s, solver="free_majorana"); fails = False
            except Exception: fails = True
            if fails == ("ignored" in said): bad.append(f"{f}, {p} = {x}: " + ("said to be ignored, but the solver refuses" if fails else "used or ignored without a word"))
    return not bad, "; ".join(bad) or "refused at once, or ignored with a warning"

@check("V38-6", "rule: an open boundary that is not used is refused or named")
def _():
    out = {}
    for b in (dict(boundary="open"), dict(boundary="cylinder"), dict(bc_x="open", bc_y="open")):
        try: _s, said = _spec(**HH, K=1.2, **b); out[str(b)] = "named" if "boundary" in said or "bc_x" in said else "silent"
        except ValueError: out[str(b)] = "refused"
    quiet = not _spec(**HH, K=1.2)[1] and not _spec(**HH, K=1.2, boundary="periodic")[1]
    return "silent" not in out.values() and quiet, f"{out}; " + ("no warning without the input" if quiet else "warning without the input")

@check("V38-7", "rule: the scan command prints a result line for every solver and point")
def _():
    hz = round(float(_rng(7).uniform(3., 5.)), 2); bad = []
    for m, sol in (("hubbard_1d", ("ed", "mps")), ("spin1_haldane_chain", ("camps", "ed"))):
        q = subprocess.run([sys.executable, "-m", "equipoise.cli", "scan", "--model", m, "--sites", "4", "--param", "hz", "--values", f"0,{hz}", "--solvers", ",".join(sol)], capture_output=True, text=True, timeout=120)
        rows = [l for l in q.stdout.split("\n") if l.strip().startswith("hz = ")]; bad += [f"{m}: {len(rows)} result lines for 2 points and the solvers {sol}"]*(len(rows) != 4 or any(sum(s in l for l in rows) < 2 for s in sol))
    return not bad, "; ".join(bad) or "four lines for two solvers and two points"

@check("V38-8", "own count of the closed walks of ten bonds on the infinite lattice")
def _():
    from equipoise.kitaev3d import KitaevHyperhoneycomb3D
    from equipoise.lab import analyze_model
    h = KitaevHyperhoneycomb3D(6, 6, 6); nb = [[] for _ in range(h.P)]
    for a, b, *_ in h.bonds: nb[a].append(b); nb[b].append(a)
    def walk(p): return sum((w == p[0]) if len(p) == 10 else (w not in p and walk(p+[w])) for w in nb[p[-1]] if len(p) < 10 or w == p[0])
    per = sum(walk([s]) for s in range(4))/20; n = analyze_model(_spec(**{**HH, "l3": 3}, K=1.2)[0])["hamiltonian_summary"]["num_elementary_plaquettes"]
    return n == 12*per, f"{per:g} loops of ten bonds per cell; 2x2x3 cells: {n} plaquettes reported, {12*per:g} counted"

@check("V38-9", "rule: kappa acts on the Majorana QMC or is refused; if it acts: own ground state of the 32 spins at T = 0.02 K")
def _():
    from equipoise import run_experiment
    from equipoise.lab import SolverRefusalError
    kap = round(float(_rng(9).uniform(.12, .25)), 3); out = []; ok = True
    for bc in ({}, dict(boundary="periodic")):
        s, _w = _spec(**HH, K=1.2, kappa=kap, **bc)
        try: e = 32*float(run_experiment(s, solver="majorana_qmc", temperature=.02, n_sweeps=300, seed=1)["observables"]["energy_per_spin"][0])
        except SolverRefusalError: out.append(f"{bc}: refused"); continue
        except RuntimeError as err: return None, f"{bc}: needs the C++ extension ({str(err)[:60]})"
        ref = Sectors(*_terms(s)).ground(); ok &= abs(e-ref) < .03*abs(ref); out.append(f"{bc}: energy {e:.4f}, ground state {ref:.4f}")
    return ok, f"kappa = {kap}; " + "; ".join(out)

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
