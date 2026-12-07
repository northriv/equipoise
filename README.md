# Equipoise

**English** | [日本語](./README.ja.md)

**Equipoise** is a lightweight Python + NumPy library for numerical experiments on quantum spin systems and discrete lattice dynamics: **exact zero-bias (`TV = 0`) finite-group sampling**, **rejection-free bijections onto the discrete spinor group** $\mathrm{SU}(2, \mathbb{F}_{8191^2}) \cong \mathrm{SL}(2, \mathbb{F}_{8191})$ **(`Versor`)**, **drift-free finite-field scattering networks**, and **projective readout, topological invariants, and real-time dynamics across Pauli stabilizer states, 2D/3D Kitaev spin liquids, and 2-spin exchange models**. It is not a drop-in replacement for general-purpose statevector simulators; instead, it exploits solvable algebraic and gauge structures (see [Scope & Prior Work](#scope--prior-work)) to bypass the $2^P$ exponential Hilbert-space wall on a standard laptop—reaching hundreds to 10,000+ spins where tractable while cross-checking directly against exact $2^P$ statevectors (`P <= 18`) inside one codebase.

## Scale & Practical Utility

By matching each model to its natural algebraic representation, Equipoise avoids storing $2^P$ amplitudes whenever exact symmetries allow (each representation carries strict model-specific constraints):

- **Pauli stabilizer states (up to 4,096 spins; 10,000 to 1,000,000 spins for 2D Toric Code closed loops)**: Stored in $P(2P+1)$ bits (`5.1 KiB` payload at `P = 144`, `256.1 KiB` at `P = 1,024`) with polynomial-time Clifford evolution and `uint64` bit-packed `affine_flag_born_pin`. On the 2D Toric Code, dual-graph matroid spanning-forest decomposition (`sample_closed_loop_config_graph`) produces bit-for-bit identical closed-loop configurations to dense `affine_flag_born_pin` in $O(P\alpha(P))$ time.
- **2D/3D Kitaev spin liquids (hundreds to thousands of spins; 100,000 spins for real-time propagation)**: Reduced within fixed $\mathbb{Z}_2$ flux sectors to $P \times P$ free-Majorana matrices to evaluate Chern and 3D Floquet winding numbers, 3D Weyl nodes, microscopic Kato adiabatic 4-vortex non-Abelian braiding, and sudden-quench dynamical spin correlations.
- **Exact full statevectors (up to 18 spins, `4.00 MiB` state array)**: Used for non-integrable exchange level statistics and machine-precision cross-checks against stabilizer and Majorana reductions.

| Model / Operation | Spins `P` | Representation Payload* | Runtime (Python + NumPy) | Runtime (Optional [`cpp/`](./cpp/README.md) Sparse / NEON) |
| :--- | :---: | :---: | :---: | :---: |
| Clifford stabilizer + `affine_flag_born_pin` | `144` | `5.1 KiB` (packed tableau) | encode `23.1 ms` / pin `2.4 ms` | encode `0.31 ms` / pin `0.02 ms` |
| Clifford stabilizer + `affine_flag_born_pin` | `1,024` | `256.1 KiB` (packed tableau) | `uint64` pin `645 ms` | `Sp(2048)` encode `31.8 ms` / pin `2.5 ms` |
| 2D Toric Code loop Born pinning | `10,000` / `1,000,000` | `1.2 KiB` / `122 KiB` | `10,000` spins `14.7 ms` | **`1,000,000` spins (`500×1000`) `58.2 ms`** |
| 2D Kitaev microscopic Kato 4-vortex braid | `512` (`16×16`) | `2.00 MiB` (dense) / `~75 KiB` (sparse) | 132-step dense `eigh` `13.5 s` | **`SimplicialLDLT` inverse iter `0.30 s` (`45x`)** |
| 2D Kitaev microscopic Kato 4-vortex braid | `4,608` (`48×48`) | `~660 KiB` (sparse matrix) | — | **`24.6 s` (SU(2) trace `0.50002`)** |
| 2D Kitaev sign-free Majorana QMC (`C_v`, `S`) | `128` (`8×8`, 20 replicas × 70 sweeps) | `32 KiB` (bipartite `G=MᵀM`) | `17.0 s` (91k MC steps) | **GCD replica exchange `0.65 s` (`26x`)** |
| 2D Honeycomb Majorana QMC scaling | `128`–`512` (`8²`–`16²`, 56 replicas) | `32 KiB`–`512 KiB` (`G=MᵀM`) | — | **34.4M MC steps (non-diverging `C_v ≈ 0.31–0.34`)** |
| 3D Hyperhoneycomb Majorana QMC transition | `108`–`864` (`3³`–`6³`, 56 replicas) | `23 KiB`–`1.42 MiB` (`G=MᵀM`) | — | **44.7M MC steps (`C_v` peak `10.72`, `χ_W = 76.9`)** |
| `[111]`-field Kitaev CAMPS (`C_flux` + `Cl_2` + MPS) | `18`–`30` (`3×3`–`5×3` cyl., `dim = 2^30`) | `~36 KiB`–`~180 KiB` (Pauli table + MPS) | `P=12` (`χ=8`) `0.5 s` | **`P=18` (`h=0`, `χ=16`) err `1.7e-15` (`0.04 s`, `84%` `S_EE` removed) / `P=30` scan** |
| 2D Kitaev real-time Majorana edge packet | `100,000` (`250×200`) | `~14 MiB` (ELLPACK-9) | — | **NEON Bessel–Chebyshev (`t=10`) `28.2 ms`** |
| Full statevector pure-exchange Floquet | `18` | `4.00 MiB` (`complex128` vector) | 72-gate Floquet evolution `33.7 ms` | — |

*\*Payload denotes the size of the mathematical data structure itself, excluding Python interpreter process overhead. Measured on Apple Silicon macOS.*

![Kitaev Topological Spin Liquids & Real-Time Dynamics Showcase](./docs/kitaev_showcase.png)

![Kitaev Honeycomb Majorana QMC Thermodynamics, Half-Integer Thermal Hall & Dynamical Spin Structure Factor](./docs/kitaev_thermodynamics_sqw.png)

![2D Kitaev Honeycomb Finite-Temperature Crossover Convergence & Finite-Size Scaling](./docs/honeycomb_2d_qmc.png)

![3D Hyperhoneycomb (10,3)b Finite-Temperature Topological Phase Transition & Finite-Size Scaling](./docs/hyperhoneycomb_3d_qmc.png)

![[111]-Field Antiferromagnetic Kitaev Honeycomb CAMPS Entanglement Decomposition & Phase Diagram](./docs/kitaev_magnetic_field_camps.png)

## Core Components

1. **`VersorGroupM13` (`Versor`)** — Finite-field counterpart of the spin-1/2 rotation group $\mathrm{SU}(2, \mathbb{F}_{8191^2}) \cong \mathrm{SL}(2, \mathbb{F}_{8191})$ (549,554,503,680 elements, 99.96338% of $2^{39}$) over the Mersenne prime $M_{13} = 8191 = 2^{13} - 1$. Exploiting the discrete U(1) phase circle $\lvert U(1, \mathbb{F}_{8191^2}) \rvert = 8192 = 2^{13}$ and a branchless `O(1)` discrete-logarithm table, it maps $\{0, \dots, p(p^2 - 1) - 1\}$ to group elements via the stratification into 2 singular Hopf circles ($2 \times 2^{13} = 2^{14}$ elements) and 8,189 generic double-phase orbits ($2^{26}$ elements each), using 13-bit shifts for index slicing alongside lookup tables and $\mathbb{F}_{8191^2}$ multiplications (including 38↔39-bit serialization and index-level group multiplication / inversion).
2. **`FiniteUnitaryMeshM13`** — Finite-field counterpart of a multi-channel Chalker–Coddington / Mach–Zehnder interferometer (MZI) brickwall scattering network: an exact Floquet / Kac walk over $U(2, \mathbb{F}_{8191^2})$ exhibiting exact algebraic Loschmidt-echo time-reversal recovery with zero floating-point drift (`P_fail = 0`), paired with a positive-definite Hermitian matrix lift for visualization.
3. **`SymplecticCliffordSimulator` & `affine_flag_born_pin`** — Pauli stabilizer spin simulator (states pinned by commuting multi-spin plaquette projectors on $\mathbb{F}_2^{P \times (2P+1)}$, default `P = 144` spins, up to `P = 4,096` spins) featuring Koenig–Smolin exact uniform $\mathrm{Sp}(2P, \mathbb{F}_2)$ Floquet Clifford sampling (`TV = 0`), projective ancilla-spin readout, and `uint64` bit-packed **quenched hierarchical Zeeman pinning** (`affine_flag_born_pin` / `measure_z`) that lifts the degeneracy of the classical Ising ground-state manifold in a measurement-order- and history-invariant manner.
4. **`ExchangeSpinSimulator` & `QuantumExpanderSimulator`** — Zero-field (`B = 0`, no 1-spin Zeeman terms) 2-spin exchange Floquet simulator (`P <= 18` spins) supporting isotropic Heisenberg exchange (conserving the $S_{\mathrm{tot}} = 0$ Resonating Valence Bond singlet subspace with exact immunity to uniform SU(2) rotations), parity-conserving anisotropic XYZ exchange, and Dzyaloshinskii–Moriya (DM) antisymmetric spin-orbit exchange (which breaks all unitary spin-rotation symmetries while preserving spin-1/2 time reversal $\Theta = (i\sigma^y)^{\otimes P}\mathcal{K}$ on each bond). Includes direct verification of Floquet time-reversal $\Theta U_F \Theta^{-1} = U_F^{-1}$ (`floquet_time_reversal_error`), branch-cut-safe Kramers doublet reduction (`kramers_doublet_splittings`), and consecutive quasienergy gap-ratio diagnostics $\langle r \rangle$ (`adjacent_gap_ratio`) across **Dyson's Threefold Way (circular ensembles COE / CUE / CSE)**, alongside the local-field `QuantumExpanderSimulator`.
5. **`KitaevToricCode` / `KitaevToricCode3D` & `KitaevHoneycombModel` / `KitaevHyperhoneycomb3D`** — 2D and 3D Abelian, Non-Abelian Ising, and Weyl topological spin liquids with exact real-time non-equilibrium dynamics. `KitaevToricCode` and `KitaevToricCode3D` realize $\mathbb{Z}_2$ toric codes on $T^2$ and $T^3$ in the Pauli stabilizer formalism, featuring zero-bias flat $\mathbb{Z}_2$ gauge connection sampling via `affine_flag_born_pin` (`TV = 0`), 2D *e*–*m* braiding and 3D point-around-loop Hopf linking (`-1`, verifying the 6-face cube Bianchi identity), and region-deformable Kitaev–Preskill topological entanglement entropy ($S_{\mathrm{topo}} = -1$ bit). `KitaevHoneycombModel` (2D) and `KitaevHyperhoneycomb3D` (β-Li₂IrO₃ `(10,3)b` trivalent 3D lattice) solve static $H_K + H_\kappa$ and zero-field (`B = 0, kappa = 0`) chiral 3-step 2-spin Floquet exchange $U_z U_y U_x$, evaluating Fukui–Hatsugai–Suzuki Chern numbers, Rudner–Lindner–Berg–Levin 3-torus winding numbers $(W_0, W_\pi)$, 3D Majorana Weyl node slice-Chern jumps $C(k_1) \in \{0, \pm 1\}$, microscopic Kato 4-vortex braiding lifted via Spin(4) to the physical parity-projected qubit, and **exact real-time dynamics** (vison-quench Bogoliubov determinants for dynamical spin correlations $\langle \sigma_a^\alpha(t)\sigma_b^\alpha(0)\rangle$ cross-checked against $2^P$ spin evolution, plus chiral Majorana boundary wavepackets bypassing site vacancies without backscattering).

## Scope & Prior Work

### `Versor` & Finite-Field Spinor Stratification

The isomorphism $\mathrm{SU}(2, \mathbb{F}_{p^2}) \cong \mathrm{SL}(2, \mathbb{F}_p)$ is classical, and the discrete U(1) phase circle of order $2^{13}$ over the Mersenne Gaussian field is the same algebraic structure used by finite-field Fourier transforms over $\mathrm{GF}(q^2)$ [Reed–Truong] and by Circle STARKs [Haböck–Levit–Papini]. A plain ranking of transfer matrices in $\mathrm{SL}(2, \mathbb{F}_p)$ — indexing the nonzero first column, then the single free parameter left by `det = 1` — is also a rejection-free `O(1)` bijection and is faster in NumPy (`examples/naive_sl2_ranking.py`).

Because $\lvert \mathrm{SL}(2, \mathbb{F}_{8191}) \rvert = 8191 \times 8190 \times 8192 = 2^{14} \cdot 4095 \cdot 8191$ has 2-Sylow order $2^{14}$, $\mathrm{SU}(2, \mathbb{F}_{8191^2})$ itself contains no direct-product subgroup of order $2^{26}$ (its maximal torus has rank 1 and order $2^{13}$). Instead, since $p = 8191 \equiv 3 \pmod 4$ admits no nonzero isotropic elements ($a^2 + b^2 \equiv 0 \iff a = b = 0$), partitioning $\lvert u_1 \rvert^2 + \lvert u_2 \rvert^2 \equiv 1$ by $s = \lvert u_1 \rvert^2 \in \mathbb{F}_p$ decomposes the group without duplicates or gaps into:

$$
\lvert \mathrm{SU}(2, \mathbb{F}_{8191^2}) \rvert = 2 \times 2^{13} + 8189 \times 2^{26} = 549{,}554{,}503{,}680
$$

Here $2 \times 2^{13}$ corresponds to $s \in \{1, 0\}$ (2 singular Hopf circles, `idx < 16384`, carrying one 13-bit phase), and $8189 \times 2^{26}$ corresponds to $s \in \{2, \dots, 8190\}$ (8,189 generic double-phase orbits after `q - 2` shift, carrying two independent 13-bit phases). Each generic $2^{26}$ stratum is a set-theoretic free orbit of the ambient $U(2, \mathbb{F}_{8191^2})$ diagonal phase action (a discrete Clifford torus as a subset, not a subgroup of SU(2)).

### `FiniteUnitaryMeshM13`

A finite field has no positive-definite inner product, so $\mathbb{F}_{p^2}$ amplitudes carry no quantum-mechanical Born probabilities [Schumacher–Westmoreland]. The network is an exact random walk on a finite unitary group with scattering-mesh geometry, not a physical wave-optics or quantum-transport simulation; exact time-reversal follows from exact modular arithmetic, and the Hermitian density-matrix lift is a static display embedding rather than an evolved physical state.

### `SymplecticCliffordSimulator` & `affine_flag_born_pin`

Stabilizer spin simulation [Aaronson–Gottesman] and exact uniform Clifford sampling [Koenig–Smolin; van den Berg; Bravyi–Maslov] are well established, and dedicated simulators such as Stim [Gidney] are much faster and scale to larger systems (Gottesman–Knill theorem). This implementation retains commuting stabilizer generators only and performs projective readout via $\mathbb{F}_2$ Gaussian elimination; the ancilla-preparation → random Clifford → time-reversal → ancilla-projection motif corresponds to the Clifford authentication code [Barnum et al.; Aharonov–Ben-Or–Eban].

**Born pinning** is an emulation-level reproducibility mechanism, not a physical effect. For any stabilizer state $\lvert \psi \rangle$, the computational ($\sigma^z$) basis support forms a degenerate classical Ising ground-state manifold $A_\psi \subseteq \{0,1\}^P$ of size $2^{r_X}$ constrained by conserved $\mathbb{Z}_2$ plaquette parities (pure-Z stabilizers). Naive canonical-state hashing effectively redraws fresh quenched disorder after each spin collapse and fails commuting measurement-order invariance. By contrast, `affine_flag_born_pin` is equivalent to applying a **quenched random longitudinal Zeeman field with hierarchically separated couplings** along a fixed site priority $\pi$:

$$
H_{\mathrm{pin}}(x) = \sum_{i=0}^{P-1} 2^{-i-1} \bigl(x_{\pi(i)} \oplus c_i\bigr), \qquad x^*(\psi) = \arg\min_{x \in A_\psi} H_{\mathrm{pin}}(x)
$$

Unlike equal-amplitude random-field Ising spin glasses (minimum-Hamming-weight coset leaders [Borges-Quintana–Borges-Trenard], NP-hard in general) or a naive application of per-item consistent sampling [Rivest] via explicit enumeration of all allowed microstates ($O(2^P)$), strict geometric priority separation ($2^{-i-1} \gt \sum_{j \gt i} 2^{-j-1}$) ensures that lower-priority fields never overturn a higher-priority optimal assignment compatible with the remaining $\mathbb{Z}_2$ constraints, reducing selection to lexicographic optimization ($O(P^3)$ reverse-column RREF). Clamping measured spins to their ground-state orientation leaves the ground state of unmeasured spins unchanged: for a fixed initial state, fixed site priority $\pi$, and fixed mask $c$ with no intermediate non-commuting operations, arbitrary sequential $\sigma^z$ measurement orders yield identical outcomes (`measure_z` maintains canonical RREF in $O(P^2)$ per spin, or $O(P^3)$ over all $P$ spins), and the probability distribution induced by a uniform mask $c \in \{0,1\}^P$ matches the Born distribution exactly (`TV = 0`) by $\mathbb{Z}_2$ zero-mode translation symmetry. When non-commuting local spin rotations are inserted between measurements, fixed non-contextual outcome assignments cannot generally reproduce quantum statistics due to Bell / Kochen–Specker contextuality (`examples/born_pinning_consistency.py`).

### `ExchangeSpinSimulator` & Dyson's Threefold Way

Exchange spin models (Heisenberg RVB singlets, XYZ, and Dzyaloshinskii–Moriya spin-orbit couplings) and adjacent gap-ratio diagnostics $\langle r \rangle$ [Oganesyan–Huse; Atas et al.] are standard condensed-matter constructions; `ExchangeSpinSimulator` integrates them into one self-contained reference environment for symmetry cross-checks. Three physical conditions are mutually independent:

1. Absence of external Zeeman fields ($\mathbf{B} = \mathbf{0}$)
2. Spin-rotation symmetry (continuous SU(2) for Heisenberg or discrete Pauli parities for XYZ, both broken by 3-axis DM spin-orbit anisotropy)
3. Floquet time-reversal symmetry:

$$
\Theta U_F \Theta^{-1} = U_F^{-1}, \qquad \Theta = (i\sigma^y)^{\otimes P}\mathcal{K}, \qquad \Theta^2 = (-1)^P
$$

Even when every step Hamiltonian is time-reversal invariant, chiral (non-palindromic) step ordering generically violates $\Theta U_F \Theta^{-1} = U_F^{-1}$, lifting Kramers degeneracy at odd $P$ ($\Theta^2 = -1$) and yielding CUE-like level statistics in generic non-integrable regimes where no residual symmetries remain; symmetric/palindromic cycles satisfy $\Theta U_F \Theta^{-1} = U_F^{-1}$ and preserve Kramers doublets. Because raw consecutive spacings in a Kramers-degenerate spectrum alternate with zero intra-doublet gaps ($\langle r \rangle = 0$), comparing against CSE requires explicit branch-cut-safe Kramers-pair reduction on the unit circle (`kramers_doublets=True`; `examples/exchange_dyson_threefold.py`). Empirical agreement of finite-size $\langle r \rangle$ ($P \le 12$) with Dyson's circular ensembles (COE / CUE / CSE) is a numerical diagnostic, distinct from algebraic symmetry classification and from proving thermodynamic spectral gaps or asymptotic unitary *t*-design convergence rates.

### `KitaevToricCode` / `KitaevHoneycombModel` & 3D / Real-Time Extensions

2D/3D $\mathbb{Z}_2$ toric codes [Kitaev 2003], topological entanglement entropy [Kitaev–Preskill], 2D honeycomb and 3D hyperhoneycomb `(10,3)b` Majorana reductions and Weyl spin liquids [Kitaev 2006; Mandal–Surendran; Hermanns–O'Brien–Trebst], lattice Chern numbers [Fukui–Hatsugai–Suzuki], vortex-bound Majorana non-Abelian statistics [Ivanov], 3-torus winding classifications of anomalous chiral Floquet phases [Rudner–Lindner–Berg–Levin; Po et al.], site vacancies [Willans–Chalker–Moessner], and flux-quench determinant dynamical spin correlations [Knolle et al.] are classic condensed-matter results integrated here to cross-check distinct representations (stabilizer, free Majorana, exact $2^P$ statevector, adiabatic holonomy, and Bogoliubov quench determinants; `examples/kitaev_topological_phases.py`, `examples/kitaev_3d_and_dynamics.py`).

- **Anomalous chiral Floquet phases**: Static band Chern numbers $\nu_F = W_\pi - W_0$ miss anomalous Floquet phases where $W_0 = W_\pi = \pm 1$ ($\nu_F = 0$), so `floquet_winding_numbers` evaluates $(W_0, W_\pi)$ separately.
- **Microscopic Kato 4-vortex braiding**: `braid_four_vortices_kato` (and its sparse `SimplicialLDLT` counterpart in `KitaevHoneycombCpp`) does **not** plug in analytical Ivanov matrices: it deforms bond couplings $u_e(\theta) = \cos\theta$ of the microscopic $P \times P$ Majorana Hamiltonian $K(u(\theta))$ along lattice exchange paths, accumulates Kato polar parallel transport $V \leftarrow P_4\,\mathrm{polar}(P_4^T V)$ while tracking the minimum instantaneous excitation gap $\Delta_{\min}$, closes the $\mathbb{Z}_2$ site gauge with basepoint-independent spectator-trace fixing ($\mathrm{Tr}\,O \gt 0$), and lifts $O_{12}, O_{23} \in \mathrm{SO}(4)$ via `spinor_fock_lift_so4` onto the physical $\mathbb{Z}_2$ gauge-parity-projected 2-state qubit $U_{\pm}^{\mathrm{phys}} \in \mathrm{SU}(2)$, verifying convergence to Ivanov's non-Abelian Ising limit:

$$
\lVert [O_{12}, O_{23}] \rVert_F \to \sqrt{6}, \qquad \frac{1}{2} \left\lvert \mathrm{Tr}\!\left(U_{12}^{\mathrm{phys}} U_{23}^{\mathrm{phys}} U_{12}^{\mathrm{phys}\,\dagger} U_{23}^{\mathrm{phys}\,\dagger}\right) \right\rvert \to \frac{1}{2}
$$

- **Sign-problem-free Majorana QMC (2D crossover convergence vs 3D phase transition) & half-integer thermal Hall conductance**: `thermodynamics_majorana_qmc` (and its C++ bipartite `O(1)` rank-update + low-temperature discrete geometric residence-time BKL / 2-stage plaquette delayed-acceptance Metropolis + Apple GCD replica-exchange counterparts in `KitaevHoneycombCpp` and `KitaevHyperhoneycomb3DCpp`) samples the exact free-Majorana weight $Z_F(u, \beta)$ over independent $\mathbb{Z}_2$ gauge bonds with zero detailed-balance approximation [Bortz–Kalos–Lebowitz; Christen–Fox; Nasu–Udagawa–Motome 2014a, 2014b]. Using the same antisymmetric local plaquette surrogate $\widetilde{\Delta}_e(u \oplus e) = -\widetilde{\Delta}_e(u)$ and Christen–Fox 2-stage acceptance probability $p_e^{\mathrm{DA}}(u) = \min(1, e^{\widetilde{\Delta}_e(u)})\min(1, e^{\Delta_e(u) - \widetilde{\Delta}_e(u)})$ inside both low-temperature BKL tower selection ($\Sigma(u) \le 3$, advancing discrete geometric residence times $P(K = k) = (1 - p_{\mathrm{av}}(u))^{k-1} p_{\mathrm{av}}(u)$ across sweep boundaries with fixed sweep measurements every $N_{\mathrm{flip}}$ trials) and high-temperature 2-stage trials ($\Sigma(u) \gt 3$) makes the single-trial transition kernel identical across the entire state space ($P_{\mathrm{BKL}} \equiv P_{\mathrm{DA}}$, `TV = 0` with zero mode-switching boundary bias, verified against `exact_plaquette_flux_distribution` and delivering a `4.7x` autocorrelation-adjusted effective sample rate $N_{\mathrm{eff}}/\mathrm{s}$ speedup at the 2D `12×12` $T_L$ peak via `audit_qmc_single_chain`). In finite-size scaling runs with `N_T = 56` parallel-tempering replicas and 10-bin Jackknife error analysis, 2D honeycomb (`L = 8, 10, 12, 16`, `P = 128, 200, 288, 512` spins; `800+3,200`, `300+1,200`, `120+480`, `90+360` thermalization + measurement sweeps × `65`–`257` co-tree bonds/sweep = 34.39M MC bond-flip steps, min swap rate `52%`) exhibits size-converged, non-diverging point-vison freezeout around $T_L / J \approx 0.048$ (`C_v = 0.31, 0.34, 0.30, 0.34±0.02` across `L = 8..16` and $\chi_W(T) = L^2 \mathrm{Var}(\bar{W}_p) \to 1$ free-vison-gas saturation `<= 1.22`). By contrast, 3D hyperhoneycomb `(10,3)b` (`L = 3, 4, 5, 6`, `P = 108, 256, 500, 864` spins up to $\dim = 2^{864}$; `800+3,200`, `280+1,020`, `50+200`, `90+360` thermalization + measurement sweeps × `72`–`504` flippable bonds/sweep = 44.68M MC bond-flip steps evaluated in 33.09M eigensolves across `N_T = 56` replicas, `103.9 min` total including `91.9 min` for `450` sweeps at `L = 6`, min swap rate `25%`) confines decagonal flux excitations into closed loops with finite string tension, producing a genuine finite-temperature loop-proliferation phase transition around $T_c / J \approx 0.0234$ where both $C_v(T_c)$ (`0.30 -> 3.57 -> 6.09 -> 10.72±2.07`) and $\chi_W(T_c)$ (`14.9 -> 29.1 -> 46.7 -> 76.9`) diverge sharply, while 1st-moment free-energy integration $\beta F(\beta) = -\ln 2 + \int_0^\beta E(\beta')\,d\beta'$ confirms that both dimensions share the universal $(1/2)\ln 2$ entropy plateau and high-temperature itinerant Majorana peak ($T_H / J \approx 1.43\text{–}1.50$, $C_v \approx 0.152$; note that `90+360` sweeps at 3D `L = 6` / `P = 864` is a finite-sweep scaling demonstration of the diverging loop-proliferation peaks rather than a high-statistics critical-exponent extraction, as critical slowing down near $T_c$ increases integrated autocorrelation times as reflected in the `±2.07` Jackknife error bar [Nasu–Udagawa–Motome 2014a]; at small sizes, `thermodynamics_exact_sectors` with exact fermion-parity projection matches full $2^P$ spin diagonalization to machine precision). `thermal_hall_conductance` evaluates the BdG Berry-curvature integral, demonstrating exact half-integer quantization $\kappa_{xy}/T \to \pm (1/2)(\pi k_B^2 / 6\hbar)$ in the Non-Abelian Ising phase [Sumiyoshi–Fujimoto; Nasu–Yoshitake–Motome].
- **Vison-quench dynamical spin structure factor & integrability boundaries**: `dynamical_spin_correlations` and `dynamical_structure_factor` cancel $O(P)$ vacuum phase winding in the interaction picture to evaluate $S^{\alpha\alpha}(\mathbf{q} = \mathbf{0}, \omega)$, capturing both the strict 2-vison flux gap $\Delta_{2v} \approx 0.27 J$ in the gapless Dirac spin liquid ($\kappa = 0$) and the sharp vison–Majorana bound resonance at $\kappa \neq 0$ (adding generic 1-spin Zeeman fields $\mathbf{B} \neq \mathbf{0}$ or isotropic Heisenberg couplings breaks $[W_p, H] = 0$ outside the free-Majorana integrable subspace).
- **Flux-syndrome stabilizer disentangling + CAMPS for the non-integrable `[111]`-field Kitaev model (`camps.py` / `camps_eigen.hpp`)**: When a Zeeman field $H = H_K - \sum_i \mathbf{h}\cdot\boldsymbol{\sigma}_i$ breaks $[W_p, H] = 0$, the dedicated `CliffordAugmentedMPS` / `KitaevMagneticCampsCpp` module combines an analytical symplectic stabilizer circuit $C_{\mathrm{flux}}$ mapping all independent plaquettes $W_p \mapsto +Z_{q_p}$ with 2-site DMRG and 20-coset $\mathrm{Cl}_2 / (\mathrm{Cl}_1 \times \mathrm{Cl}_1)$ bond entanglement minimization directly over the rank-1 Pauli sum $H_{\mathrm{eff}} = C^\dagger H C = \sum_{m=1}^M w_m P_m$ ($M \le \frac{9}{2}P$, avoiding MPO bond-dimension blowup) [Qian–Huang–Qin; Li–Qian–Qin]. Benchmarked on antiferromagnetic Kitaev cylinders against matrix-free $2^{18}$ Lanczos ED and free-Majorana exact solutions (`3×3`, `P = 18`) and scaled to `5×3` (`P = 30`, $\dim = 2^{30}$; `examples/kitaev_magnetic_field_camps.py`), Clifford circuits remove `64%–87%` of the half-cylinder entanglement entropy across the chiral QSL regime ($h_{[111]} / \lvert J \rvert \le 0.42$; `84%` at $h = 0$, reaching `1.7e-15` energy error at `χ = 16` while running `11.9x` faster than raw MPS via automatic singular-value rank truncation) and resolve both the flux collapse $\langle W_p \rangle \to 0$ and the non-stabilizer ("magic") entanglement rise across the intermediate gapless QSL window ($0.42 \lesssim h_{[111]} / \lvert J \rvert \lesssim 0.74$) [Zhu et al.; Gohlke–Moessner–Pollmann].

## Quickstart

```python
import numpy as np
from equipoise import Versor, SymplecticCliffordSimulator, P_MERSENNE

rng = np.random.default_rng(42)

# 1. O(1) bijection & group homomorphism on SU(2, F_{8191^2}) ~= SL(2, F_8191)
a, b = Versor.sample_uniform(rng, 2)
ab = Versor.multiply_indices(a, b)
assert np.array_equal(
    Versor.index_to_sl2(ab),
    (Versor.index_to_sl2(a) @ Versor.index_to_sl2(b)) % P_MERSENNE,
)

# 2. 144-spin (16 logical + 128 ancilla) Sp(288, F_2) projective readout simulation
sim = SymplecticCliffordSimulator(num_data=16, num_syndrome=128)
bell = sim.bell_pairs_tableau(16)
circuit = sim.sample_clifford_circuit(rng)
encoded = sim.encode_with_ancillas(bell, circuit)
ok, prob, _, recovered = sim.project_ancilla_syndromes(encoded, circuit, rng)
assert ok and prob == 1.0 and np.array_equal(recovered, bell)
```

## Running Tests & Demo

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 examples/demo.py
PYTHONPATH=src python3 examples/naive_sl2_ranking.py
PYTHONPATH=src python3 examples/born_pinning_consistency.py
PYTHONPATH=src python3 examples/exchange_dyson_threefold.py
PYTHONPATH=src python3 examples/kitaev_topological_phases.py
PYTHONPATH=src python3 examples/kitaev_3d_and_dynamics.py
PYTHONPATH=src python3 examples/scale_benchmarks.py
PYTHONPATH=src python3 examples/generate_kitaev_figure.py
PYTHONPATH=src:cpp python3 examples/kitaev_thermodynamics_and_spectra.py
PYTHONPATH=src:cpp python3 examples/honeycomb_2d_qmc_600s.py --quick
PYTHONPATH=src:cpp python3 examples/hyperhoneycomb_3d_qmc_600s.py --quick
PYTHONPATH=src:cpp python3 examples/kitaev_magnetic_field_camps.py --quick
```

An optional standalone C++20 + `Eigen` + `pybind11` acceleration module bundling **KAME**'s formally verified lock-free Software Transactional Memory (`kamestm`) and 4-tier lock-free pool allocator (`kamepoolalloc`)—providing barrier-free 1D causal-wavefront 56-replica Parallel Tempering QMC (`TV = 0`, exact floating-point parity with synchronous parallel tempering), cooperative cross-field `[111]` `CAMPS` phase scanning (`scan_field_111_stm`, `5.8x` work-stealing speedup + adiabatic STM Snapshot cross-seeding), 64-byte-aligned `PooledComplexMatrixSlab` bond environments, bit-packed NEON stabilizer RREF, sparse `SimplicialLDLT` Kato 4-vortex braiding, NEON Bessel–Chebyshev propagation, and multi-core Global Clifford Classical Shadows—is provided in [`cpp/`](./cpp/README.md).

## Origin & Making-Of

Equipoise began as a numerical study of many-body scrambling and time-reversal recovery (Loschmidt echoes) in quantum spin chains. Moving from `complex128` floating-point arithmetic—where `libm` rounding drift breaks exact unitarity and time-reversal symmetry at long times—to the Mersenne Gaussian field $\mathbb{F}_{8191^2}$ ($M_{13} = 2^{13} - 1$) exposed a structural sweet spot: a discrete U(1) phase circle of exact order $2^{13} = 8192$ and a spinor group $\mathrm{SU}(2, \mathbb{F}_{8191^2}) \cong \mathrm{SL}(2, \mathbb{F}_{8191})$ filling 99.963% of $2^{39}$ (`Versor`).

The library was built through more than six rounds of adversarial collaboration between **Gemini 4 Carbon** (design and implementation) and **Opus 5.0/5.5** (independent critique via executable Python counterexample and exhaustive-enumeration scripts). Key milestones—the U(1) phase-invariance argument for single-layer `TV = 0`, scaling beyond the Hilbert-space RAM wall to 144-spin Pauli stabilizer states, formulating **Born pinning** as quenched Zeeman pinning on degenerate Ising manifolds, and reframing the 3-sphere map as a rejection-free bijection onto a non-abelian finite group—and even the name *Equipoise* itself emerged directly from that back-and-forth.

## References

- I. S. Reed and T. K. Truong, "The use of finite fields to compute convolutions," *IEEE Trans. Inf. Theory* **21**, 208–213 (1975). [doi:10.1109/TIT.1975.1055352](https://doi.org/10.1109/TIT.1975.1055352)
- U. Haböck, D. Levit, and S. Papini, "Circle STARKs," IACR Cryptology ePrint Archive 2024/278 (2024). [eprint.iacr.org/2024/278](https://eprint.iacr.org/2024/278)
- B. Schumacher and M. D. Westmoreland, "Modal quantum theory," [arXiv:1010.2929](https://arxiv.org/abs/1010.2929) (2010).
- S. Aaronson and D. Gottesman, "Improved simulation of stabilizer circuits," *Phys. Rev. A* **70**, 052328 (2004). [doi:10.1103/PhysRevA.70.052328](https://doi.org/10.1103/PhysRevA.70.052328), [arXiv:quant-ph/0406196](https://arxiv.org/abs/quant-ph/0406196)
- R. Koenig and J. A. Smolin, "How to efficiently select an arbitrary Clifford group element," *J. Math. Phys.* **55**, 122202 (2014). [doi:10.1063/1.4903507](https://doi.org/10.1063/1.4903507), [arXiv:1406.2170](https://arxiv.org/abs/1406.2170)
- E. van den Berg, "A simple method for sampling random Clifford operators," *Proc. IEEE Int. Conf. Quantum Computing and Engineering (QCE)*, 54–59 (2021). [doi:10.1109/QCE52317.2021.00021](https://doi.org/10.1109/QCE52317.2021.00021), [arXiv:2008.06011](https://arxiv.org/abs/2008.06011)
- S. Bravyi and D. Maslov, "Hadamard-free circuits expose the structure of the Clifford group," *IEEE Trans. Inf. Theory* (2021). [doi:10.1109/TIT.2021.3081415](https://doi.org/10.1109/TIT.2021.3081415), [arXiv:2003.09412](https://arxiv.org/abs/2003.09412)
- C. Gidney, "Stim: a fast stabilizer circuit simulator," *Quantum* **5**, 497 (2021). [doi:10.22331/q-2021-07-06-497](https://doi.org/10.22331/q-2021-07-06-497), [arXiv:2103.02202](https://arxiv.org/abs/2103.02202)
- H. Barnum, C. Crépeau, D. Gottesman, A. Smith, and A. Tapp, "Authentication of quantum messages," *Proc. 43rd IEEE FOCS* (2002). [doi:10.1109/SFCS.2002.1181969](https://doi.org/10.1109/SFCS.2002.1181969), [arXiv:quant-ph/0205128](https://arxiv.org/abs/quant-ph/0205128)
- D. Aharonov, M. Ben-Or, and E. Eban, "Interactive proofs for quantum computations," [arXiv:0810.5375](https://arxiv.org/abs/0810.5375) (2008).
- M. Borges-Quintana and M. A. Borges-Trenard, "Computing coset leaders and leader codewords of binary codes," [arXiv:1211.5568](https://arxiv.org/abs/1211.5568) (2012).
- R. L. Rivest, "Consistent sampling with replacement," [arXiv:1808.10016](https://arxiv.org/abs/1808.10016) (2018).
- V. Oganesyan and D. A. Huse, "Localization of interacting fermions at high temperature," *Phys. Rev. B* **75**, 155111 (2007). [doi:10.1103/PhysRevB.75.155111](https://doi.org/10.1103/PhysRevB.75.155111), [arXiv:cond-mat/0610854](https://arxiv.org/abs/cond-mat/0610854)
- Y. Y. Atas, E. Bogomolny, O. Giraud, and G. Roux, "Distribution of the ratio of consecutive level spacings in random matrix ensembles," *Phys. Rev. Lett.* **110**, 084101 (2013). [doi:10.1103/PhysRevLett.110.084101](https://doi.org/10.1103/PhysRevLett.110.084101), [arXiv:1212.5611](https://arxiv.org/abs/1212.5611)
- A. Yu. Kitaev, "Fault-tolerant quantum computation by anyons," *Ann. Phys.* **303**, 2–30 (2003). [doi:10.1016/S0003-4916(02)00018-0](https://doi.org/10.1016/S0003-4916(02)00018-0), [arXiv:quant-ph/9707021](https://arxiv.org/abs/quant-ph/9707021)
- A. Kitaev, "Anyons in an exactly solved model and beyond," *Ann. Phys.* **321**, 2–111 (2006). [doi:10.1016/j.aop.2005.10.005](https://doi.org/10.1016/j.aop.2005.10.005), [arXiv:cond-mat/0506438](https://arxiv.org/abs/cond-mat/0506438)
- A. Kitaev and J. Preskill, "Topological entanglement entropy," *Phys. Rev. Lett.* **96**, 110404 (2006). [doi:10.1103/PhysRevLett.96.110404](https://doi.org/10.1103/PhysRevLett.96.110404), [arXiv:hep-th/0510092](https://arxiv.org/abs/hep-th/0510092)
- D. A. Ivanov, "Non-Abelian statistics of half-quantum vortices in *p*-wave superconductors," *Phys. Rev. Lett.* **86**, 268–271 (2001). [doi:10.1103/PhysRevLett.86.268](https://doi.org/10.1103/PhysRevLett.86.268), [arXiv:cond-mat/0005069](https://arxiv.org/abs/cond-mat/0005069)
- T. Fukui, Y. Hatsugai, and H. Suzuki, "Chern numbers in discretized Brillouin zone: efficient method of computing (spin) Hall conductances," *J. Phys. Soc. Jpn.* **74**, 1674–1677 (2005). [doi:10.1143/JPSJ.74.1674](https://doi.org/10.1143/JPSJ.74.1674), [arXiv:cond-mat/0503172](https://arxiv.org/abs/cond-mat/0503172)
- M. S. Rudner, N. H. Lindner, E. Berg, and M. Levin, "Anomalous edge states and the bulk-edge correspondence for periodically driven two-dimensional systems," *Phys. Rev. X* **3**, 031005 (2013). [doi:10.1103/PhysRevX.3.031005](https://doi.org/10.1103/PhysRevX.3.031005), [arXiv:1212.3324](https://arxiv.org/abs/1212.3324)
- H. C. Po, L. Fidkowski, T. Morimoto, A. C. Potter, and A. Vishwanath, "Chiral Floquet phases of many-body localized bosons," *Phys. Rev. X* **6**, 041070 (2016). [doi:10.1103/PhysRevX.6.041070](https://doi.org/10.1103/PhysRevX.6.041070), [arXiv:1609.00006](https://arxiv.org/abs/1609.00006)
- S. Mandal and N. Surendran, "Exactly solvable Kitaev model in three dimensions," *Phys. Rev. B* **79**, 024426 (2009). [doi:10.1103/PhysRevB.79.024426](https://doi.org/10.1103/PhysRevB.79.024426), [arXiv:0801.0229](https://arxiv.org/abs/0801.0229)
- M. Hermanns, K. O'Brien, and S. Trebst, "Weyl spin liquids," *Phys. Rev. Lett.* **114**, 157202 (2015). [doi:10.1103/PhysRevLett.114.157202](https://doi.org/10.1103/PhysRevLett.114.157202), [arXiv:1412.0485](https://arxiv.org/abs/1412.0485)
- A. J. Willans, J. T. Chalker, and R. Moessner, "Disorder in a quantum spin liquid: flux binding and local moment formation," *Phys. Rev. Lett.* **104**, 237203 (2010). [doi:10.1103/PhysRevLett.104.237203](https://doi.org/10.1103/PhysRevLett.104.237203), [arXiv:1003.5502](https://arxiv.org/abs/1003.5502)
- J. Knolle, D. L. Kovrizhin, J. T. Chalker, and R. Moessner, "Dynamics of a two-dimensional quantum spin liquid: signatures of emergent Majorana fermions and fluxes," *Phys. Rev. Lett.* **112**, 207203 (2014). [doi:10.1103/PhysRevLett.112.207203](https://doi.org/10.1103/PhysRevLett.112.207203), [arXiv:1308.4336](https://arxiv.org/abs/1308.4336)
- J. Nasu, M. Udagawa, and Y. Motome, "Quantum disorder in the three-dimensional Kitaev model: mean-field study and Monte Carlo simulation," *Phys. Rev. Lett.* **112**, 117203 (2014). [doi:10.1103/PhysRevLett.112.117203](https://doi.org/10.1103/PhysRevLett.112.117203), [arXiv:1309.2668](https://arxiv.org/abs/1309.2668)
- J. Nasu, M. Udagawa, and Y. Motome, "Vaporization of Kitaev spin liquids," *Phys. Rev. Lett.* **113**, 197205 (2014). [doi:10.1103/PhysRevLett.113.197205](https://doi.org/10.1103/PhysRevLett.113.197205), [arXiv:1406.5415](https://arxiv.org/abs/1406.5415)
- H. Sumiyoshi and S. Fujimoto, "Quantum thermal Hall effect in a time-reversal-symmetry-broken topological superconductor in two dimensions: approach from bulk calculations," *J. Phys. Soc. Jpn.* **82**, 023602 (2013). [doi:10.7566/JPSJ.82.023602](https://doi.org/10.7566/JPSJ.82.023602), [arXiv:1211.5419](https://arxiv.org/abs/1211.5419)
- J. Nasu, J. Yoshitake, and Y. Motome, "Thermal transport in the Kitaev model," *Phys. Rev. Lett.* **119**, 127204 (2017). [doi:10.1103/PhysRevLett.119.127204](https://doi.org/10.1103/PhysRevLett.119.127204), [arXiv:1703.10395](https://arxiv.org/abs/1703.10395)
- A. B. Bortz, M. H. Kalos, and J. L. Lebowitz, "A new algorithm for Monte Carlo simulation of Ising spin systems," *J. Comput. Phys.* **17**, 10–18 (1975). [doi:10.1016/0021-9991(75)90060-1](https://doi.org/10.1016/0021-9991(75)90060-1)
- J. A. Christen and C. Fox, "Markov chain Monte Carlo using an approximation," *J. Comput. Graph. Stat.* **14**, 795–810 (2005). [doi:10.1198/106186005X76983](https://doi.org/10.1198/106186005X76983)
- X. Qian, J. Huang, and M. Qin, "Augmenting density matrix renormalization group with Clifford circuits," *Phys. Rev. Lett.* **133**, 170402 (2024). [doi:10.1103/PhysRevLett.133.170402](https://doi.org/10.1103/PhysRevLett.133.170402), [arXiv:2405.09217](https://arxiv.org/abs/2405.09217)
- X. Li, X. Qian, and M. Qin, "Disentangling the Kitaev quantum spin liquid using the Clifford circuits augmented matrix product states method," *Phys. Rev. B* (2026). [doi:10.1103/7tdt-kx4l](https://doi.org/10.1103/7tdt-kx4l), [arXiv:2511.20261](https://arxiv.org/abs/2511.20261)
- Z. Zhu, I. Kimchi, D. N. Sheng, and L. Fu, "Robust non-Abelian spin liquid and a possible intermediate phase in the antiferromagnetic Kitaev model with magnetic field," *Phys. Rev. B* **97**, 241110(R) (2018). [doi:10.1103/PhysRevB.97.241110](https://doi.org/10.1103/PhysRevB.97.241110), [arXiv:1710.07595](https://arxiv.org/abs/1710.07595)
- M. Gohlke, R. Moessner, and F. Pollmann, "Dynamical and topological properties of the Kitaev model in a [111] magnetic field," *Phys. Rev. B* **98**, 014418 (2018). [doi:10.1103/PhysRevB.98.014418](https://doi.org/10.1103/PhysRevB.98.014418), [arXiv:1804.06811](https://arxiv.org/abs/1804.06811)
- K. Kitagawa, "Formally verified lock-free software transactional memory for scientific measurement," [arXiv:2608.12024](https://arxiv.org/abs/2608.12024) (2026).

## License

- **Core Python package (`src/equipoise/`, `tests/`, `examples/`)**: MIT License. See [LICENSE](./LICENSE).
- **Optional C++20 extension (`cpp/`)**: Bundles `kamestm` and `kamepoolalloc` (`Apache-2.0 OR GPL-2.0-or-later`), distributed under `MIT AND (Apache-2.0 OR GPL-2.0-or-later)`. See [cpp/LICENSE](./cpp/LICENSE).

---

*This README was generated by Gemini 4 Carbon.*
