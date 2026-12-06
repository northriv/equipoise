# Equipoise

**English** | [日本語](./README.ja.md)

**Equipoise** is a lightweight Python + NumPy library for numerical experiments on quantum spin systems and discrete lattice dynamics: **exact zero-bias ($\mathrm{TV} = 0$) finite-group sampling**, **rejection-free bijections onto the discrete spinor group $\mathrm{SU}(2, \mathbb{F}_{8191^2}) \cong \mathrm{SL}(2, \mathbb{F}_{8191})$ (`Versor`)**, **drift-free finite-field scattering networks**, and **projective readout and level-statistics simulation on Pauli stabilizer states and zero-field 2-spin exchange models**. It is a small, self-contained, thoroughly tested set of exact and statevector reference implementations for teaching and cross-checking, built on known constructions (see [Scope & Prior Work](#scope--prior-work)); it is not a high-performance simulator.

## Core Components

1. **`VersorGroupM13` (`Versor`)** — Finite-field counterpart of the spin-$1/2$ rotation group $\mathrm{SU}(2, \mathbb{F}_{8191^2}) \cong \mathrm{SL}(2, \mathbb{F}_{8191})$ ($549{,}554{,}503{,}680$ elements, $99.96338\%$ of $2^{39}$) over the Mersenne prime $M_{13} = 8191 = 2^{13}-1$. Exploiting the discrete $U(1)$ phase circle $|U(1, \mathbb{F}_{8191^2})| = 8192 = 2^{13}$ and a branchless $O(1)$ discrete-logarithm table, it maps $\{0, \dots, p(p^2-1)-1\}$ to group elements via the stratification into 2 singular Hopf circles ($2 \times 2^{13} = 2^{14}$ elements) and $8{,}189$ generic double-phase orbits ($2^{26}$ elements each), using 13-bit shifts for index slicing alongside lookup tables and $\mathbb{F}_{8191^2}$ multiplications (including 38↔39-bit serialization and index-level group multiplication / inversion).
2. **`FiniteUnitaryMeshM13`** — Finite-field counterpart of a multi-channel Chalker–Coddington / Mach–Zehnder interferometer (MZI) brickwall scattering network: an exact Floquet / Kac walk over $U(2, \mathbb{F}_{8191^2})$ exhibiting exact algebraic Loschmidt-echo time-reversal recovery with zero floating-point drift ($P_{\text{fail}} = 0$), paired with a positive-definite Hermitian matrix lift for visualization.
3. **`SymplecticCliffordSimulator` & `affine_flag_born_pin`** — Pauli stabilizer spin simulator (states pinned by commuting multi-spin Kitaev-type plaquette projectors on $\mathbb{F}_2^{P \times (2P+1)}$, default $P = 144$ spins, $5{,}202\text{ B}$ bit-packed) featuring Koenig–Smolin exact uniform $\mathrm{Sp}(2P, \mathbb{F}_2)$ Floquet Clifford sampling ($\mathrm{TV} = 0$), projective ancilla-spin readout, and $O(P^3)$ **quenched hierarchical Zeeman pinning** (`affine_flag_born_pin` / `measure_z`) that lifts the degeneracy of the classical Ising ground-state manifold in a measurement-order- and history-invariant manner.
4. **`ExchangeSpinSimulator` & `QuantumExpanderSimulator`** — Zero-field ($\mathbf{B} = \mathbf{0}$, no 1-spin Zeeman terms) 2-spin exchange Floquet simulator ($P \le 18$ spins) supporting isotropic Heisenberg exchange (conserving the $S_{\mathrm{tot}} = 0$ Resonating Valence Bond singlet subspace with exact immunity to uniform $\mathrm{SU}(2)$ rotations), parity-conserving anisotropic $XYZ$ exchange, and Dzyaloshinskii–Moriya (DM) antisymmetric spin-orbit exchange (which breaks all unitary spin-rotation symmetries while preserving spin-$1/2$ time reversal $\Theta = (i\sigma^y)^{\otimes P}\mathcal{K}$ on each bond). Includes direct verification of Floquet time-reversal $\Theta U_F \Theta^{-1} = U_F^{-1}$ (`floquet_time_reversal_error`), branch-cut-safe Kramers doublet reduction (`kramers_doublet_splittings`), and consecutive quasienergy gap-ratio diagnostics (`adjacent_gap_ratio`) across **Dyson's Threefold Way (circular ensembles COE / CUE / CSE)**, alongside the local-field `QuantumExpanderSimulator`.

## Scope & Prior Work

- **`Versor`** — The isomorphism $\mathrm{SU}(2, \mathbb{F}_{p^2}) \cong \mathrm{SL}(2, \mathbb{F}_p)$ is classical, and the order-$2^{13}$ discrete $U(1)$ phase circle of the Mersenne Gaussian field is the same algebraic structure used by finite-field Fourier transforms over $\mathrm{GF}(q^2)$ [Reed–Truong] and by Circle STARKs [Haböck–Levit–Papini]. A plain ranking of transfer matrices in $\mathrm{SL}(2, \mathbb{F}_p)$—index the nonzero first column, then the single free parameter left by $\det = 1$—is also a rejection-free $O(1)$ bijection and is faster in NumPy (`examples/naive_sl2_ranking.py`). Because $|\mathrm{SL}(2, \mathbb{F}_{8191})| = 8191 \times 8190 \times 8192 = 2^{14} \cdot 4095 \cdot 8191$ has 2-Sylow order $2^{14}$, $\mathrm{SU}(2, \mathbb{F}_{8191^2})$ itself contains no direct-product subgroup of order $2^{26}$ (its maximal torus has rank 1 and order $2^{13}$). Instead, since $p = 8191 \equiv 3 \pmod 4$ admits no nonzero isotropic elements ($a^2 + b^2 \equiv 0 \iff a = b = 0$), partitioning $|u_1|^2 + |u_2|^2 \equiv 1$ by $s = |u_1|^2 \in \mathbb{F}_p$ decomposes the group without duplicates or gaps into
  $$|\mathrm{SU}(2, \mathbb{F}_{8191^2})| = \underbrace{2 \times 2^{13}}_{\substack{s \in \{1, 0\}:\text{ 2 singular Hopf circles}\\\text{(`idx < 16384`, one 13-bit phase)}}} + \underbrace{8{,}189 \times 2^{26}}_{\substack{s \in \{2,\dots,8190\}:\text{ generic double-phase orbits}\\\text{(after `q - 2` shift, two independent 13-bit phases)}}}$$
  where each generic $2^{26}$ stratum is a set-theoretic free orbit of the ambient $U(2, \mathbb{F}_{8191^2})$ diagonal phase action (a discrete Clifford torus as a subset, not a subgroup of $\mathrm{SU}(2)$).
- **`FiniteUnitaryMeshM13`** — A finite field has no positive-definite inner product, so $\mathbb{F}_{p^2}$ amplitudes carry no quantum-mechanical Born probabilities [Schumacher–Westmoreland]. The network is an exact random walk on a finite unitary group with scattering-mesh geometry, not a physical wave-optics or quantum-transport simulation; exact time-reversal follows from exact modular arithmetic, and the Hermitian density-matrix lift is a static display embedding rather than an evolved physical state.
- **`SymplecticCliffordSimulator` & `affine_flag_born_pin`** — Stabilizer spin simulation [Aaronson–Gottesman] and exact uniform Clifford sampling [Koenig–Smolin; van den Berg; Bravyi–Maslov] are well established, and dedicated simulators such as Stim [Gidney] are much faster and scale far beyond 144 spins (Gottesman–Knill theorem). This implementation retains commuting stabilizer generators only and performs projective readout via $\mathbb{F}_2$ Gaussian elimination; the ancilla-preparation → random Clifford → time-reversal → ancilla-projection motif corresponds to the Clifford authentication code [Barnum et al.; Aharonov–Ben-Or–Eban]. **Born pinning** is an emulation-level reproducibility mechanism, not a physical effect. For any stabilizer state $|\psi\rangle$, the $\sigma^z$-basis support forms a $2^{r_X}$-fold degenerate classical Ising ground-state manifold $A_\psi \subseteq \{0,1\}^P$ constrained by conserved $\mathbb{Z}_2$ plaquette parities (pure-$Z$ stabilizers). Naive canonical-state hashing effectively redraws fresh quenched disorder after each spin collapse and fails commuting measurement-order invariance. By contrast, `affine_flag_born_pin` is equivalent to applying a **quenched random longitudinal Zeeman field with hierarchically separated couplings** $H_{\mathrm{pin}}(x) = \sum_{i=0}^{P-1} 2^{-i-1}(x_{\pi(i)} \oplus c_i)$ along a fixed site priority $\pi$ and selecting $x^*(\psi) = \arg\min_{x \in A_\psi} H_{\mathrm{pin}}(x)$. Unlike equal-amplitude random-field Ising spin glasses (minimum-Hamming-weight coset leaders [Borges-Quintana–Borges-Trenard], NP-hard in general) or a naive application of per-item consistent sampling [Rivest] via explicit enumeration of all allowed microstates ($O(2^P)$), strict priority separation ($2^{-i-1} > \sum_{j>i} 2^{-j-1}$) ensures that lower-priority fields never overturn a higher-priority optimal assignment compatible with the remaining $\mathbb{Z}_2$ constraints, reducing selection to lexicographic optimization ($O(P^3)$ reverse-column RREF). Clamping measured spins to their ground-state orientation leaves the ground state of unmeasured spins unchanged: for a fixed initial state, fixed site priority $\pi$, and fixed mask $c$ with no intermediate non-commuting operations, arbitrary sequential $\sigma^z$ measurement orders yield identical outcomes (`measure_z` maintains canonical RREF in $O(P^2)$ per spin, or $O(P^3)$ over all $P$ spins), and the probability distribution induced by a uniform mask $c \in \{0,1\}^P$ matches the Born distribution exactly ($\mathrm{TV} = 0$) by $\mathbb{Z}_2$ zero-mode translation symmetry. When non-commuting local spin rotations are inserted between measurements, fixed non-contextual outcome assignments cannot generally reproduce quantum statistics due to Bell / Kochen–Specker contextuality (`examples/born_pinning_consistency.py`).
- **`ExchangeSpinSimulator` & `QuantumExpanderSimulator`** — Exchange spin models (Heisenberg RVB singlets, $XYZ$, and Dzyaloshinskii–Moriya spin-orbit couplings) and adjacent gap-ratio diagnostics $\langle r \rangle$ [Oganesyan–Huse; Atas et al.] are standard condensed-matter constructions; `ExchangeSpinSimulator` integrates them into one self-contained reference environment for symmetry cross-checks. Note that three conditions are physically distinct: (i) absence of external Zeeman fields ($\mathbf{B} = \mathbf{0}$), (ii) spin-rotation symmetry (continuous $\mathrm{SU}(2)$ for Heisenberg or discrete Pauli parities for $XYZ$, both broken by 3-axis DM spin-orbit anisotropy), and (iii) Floquet time-reversal symmetry $\Theta U_F \Theta^{-1} = U_F^{-1}$. Even when every step Hamiltonian is $\Theta$-invariant, chiral (non-palindromic) step ordering generically violates $\Theta U_F \Theta^{-1} = U_F^{-1}$, lifting Kramers degeneracy at odd $P$ ($\Theta^2 = -1$) and yielding CUE-like level statistics in generic non-integrable regimes where no residual symmetries remain; symmetric/palindromic cycles satisfy $\Theta U_F \Theta^{-1} = U_F^{-1}$ and preserve Kramers doublets. Because raw consecutive spacings in a Kramers-degenerate spectrum alternate with zero intra-doublet gaps ($\langle r \rangle = 0$), comparing against CSE requires explicit $S^1$-branch-cut-safe Kramers-pair reduction (`kramers_doublets=True`; `examples/exchange_dyson_threefold.py`). Empirical agreement of finite-size $\langle r \rangle$ ($P \le 12$) with Dyson's circular ensembles (COE / CUE / CSE) is a numerical diagnostic, distinct from algebraic symmetry classification and from proving thermodynamic spectral gaps or asymptotic $t$-design convergence rates.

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
```

An optional standalone C++20 + `Eigen` + `pybind11` implementation (including bit-packed NEON stabilizer RREF and multi-core Global Clifford Classical Shadows) is provided in [`cpp/`](./cpp/README.md).

## Origin & Making-Of

Equipoise began as a numerical study of many-body scrambling and time-reversal recovery (Loschmidt echoes) in quantum spin chains. Moving from `complex128` floating-point arithmetic—where `libm` rounding drift breaks exact unitarity and time-reversal symmetry at long times—to the Mersenne Gaussian field $\mathbb{F}_{8191^2}$ ($M_{13} = 2^{13}-1$) exposed a structural sweet spot: a discrete $U(1)$ phase circle of exact order $2^{13} = 8192$ and a spinor group $\mathrm{SU}(2, \mathbb{F}_{8191^2}) \cong \mathrm{SL}(2, \mathbb{F}_{8191})$ filling $99.963\%$ of $2^{39}$ (`Versor`).

The library was built through more than six rounds of adversarial collaboration between **Gemini 4 Carbon** (design and implementation) and **Opus 5.0/5.5** (independent critique via executable Python counterexample and exhaustive-enumeration scripts). Key milestones—the $U(1)$ phase-invariance argument for single-layer $\mathrm{TV}=0$, scaling beyond the Hilbert-space RAM wall to 144-spin Pauli stabilizer states, formulating **Born pinning** as quenched Zeeman pinning on degenerate Ising manifolds, and reframing the 3-sphere map as a rejection-free bijection onto a non-abelian finite group—and even the name *Equipoise* itself emerged directly from that back-and-forth.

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

## License

MIT License. See [LICENSE](./LICENSE).

---

*This README was generated by Gemini 4 Carbon.*
