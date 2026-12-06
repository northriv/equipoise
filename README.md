# Equipoise

**English** | [日本語](./README.ja.md)

**Equipoise** is a lightweight Python + NumPy library for **exact zero-bias ($\mathrm{TV} = 0$) finite-group sampling**, **rejection-free $\mathrm{SL}(2, \mathbb{F}_{8191})$ group bijections (`Versor`)**, **exact finite-field analogues of interferometer meshes**, and **stabilizer / statevector syndrome simulation**. It is a small, self-contained, thoroughly tested set of exact (integer and finite-field) reference implementations for teaching and cross-checking, built on known constructions (see [Scope & Prior Work](#scope--prior-work)); it is not a high-performance simulator.

## Core Components

1. **`VersorGroupM13` (`Versor`)** — Rejection-free $O(1)$ bijection between $\{0, \dots, p(p^2-1)-1\}$ ($549{,}554{,}503{,}680$ elements, $99.96338\%$ of $2^{39}$) and the non-abelian finite group $\mathrm{SU}(2, \mathbb{F}_{8191^2}) \cong \mathrm{SL}(2, \mathbb{F}_{8191})$ over the Mersenne prime $M_{13} = 8191 = 2^{13}-1$, exploiting the dyadic unit circle $|U(1, \mathbb{F}_{8191^2})| = 8192 = 2^{13}$ and an $O(1)$ branchless discrete-logarithm lookup table; conversion uses only 13-bit shifts and includes 38↔39-bit serialization and group multiplication / inversion on indices.
2. **`FiniteUnitaryMeshM13`** — Finite-field analogue of a multi-mode Mach–Zehnder interferometer (MZI) mesh: an exact Kac walk over $U(2, \mathbb{F}_{8191^2})$ with zero floating-point rounding drift ($P_{\text{fail}} = 0$) and a Gershgorin-bounded positive-definite density-matrix lift for display.
3. **`SymplecticCliffordSimulator` & `affine_flag_born_pin`** — Aaronson–Gottesman-style binary symplectic stabilizer simulator ($\mathbb{F}_2^{P \times (2P+1)}$, default $P = 144$ qubits, $5{,}202\text{ B}$ bit-packed) with Koenig–Smolin exact uniform $\mathrm{Sp}(2P, \mathbb{F}_2)$ sampling ($\mathrm{TV} = 0$), single-pass RREF ancilla syndrome projection, and $O(P^3)$ **affine-flag Born pinning** (`measure_z` / `affine_flag_born_pin`) for order- and history-invariant deterministic computational-basis measurement.
4. **`QuantumExpanderSimulator`** — Non-Clifford statevector scrambler ($P \le 18$) with 6-state stabilizer ancillas, integer Pauli 1-design twirling, and symmetry-breaking ($U(1)$ and $\mathbb{Z}_2$) 2-qubit XYZ entanglers.

## Scope & Prior Work

- **`Versor`** — The isomorphism $\mathrm{SU}(2, \mathbb{F}_{p^2}) \cong \mathrm{SL}(2, \mathbb{F}_p)$ is classical, and the order-$2^{13}$ unit circle of the Mersenne Gaussian field is the same structure used by finite-field transforms over $\mathrm{GF}(q^2)$ [Reed–Truong] and by Circle STARKs [Haböck–Levit–Papini]. A plain ranking of $\mathrm{SL}(2, \mathbb{F}_p)$—index the nonzero first column, then the one remaining free parameter—is also a rejection-free $O(1)$ bijection and is faster in NumPy (`examples/naive_sl2_ranking.py`); what `Versor` adds is a 13-bit-aligned index layout.
- **`FiniteUnitaryMeshM13`** — A finite field has no positive-definite inner product, so amplitudes in $\mathbb{F}_{p^2}$ carry no Born-rule probabilities [Schumacher–Westmoreland]. The mesh is an exact random walk on a finite unitary group with MZI structure, not a physical optics simulation; exact reversibility follows from exact modular arithmetic. The density-matrix lift is a fixed embedding for display, not a physical state evolved by the mesh.
- **`SymplecticCliffordSimulator` & `affine_flag_born_pin`** — Stabilizer simulation [Aaronson–Gottesman] and exact uniform Clifford sampling [Koenig–Smolin; van den Berg; Bravyi–Maslov] are well established, and dedicated simulators such as Stim [Gidney] are much faster and scale far beyond 144 qubits (stabilizer circuits are classically efficient by the Gottesman–Knill theorem). This implementation keeps stabilizer rows only and measures by $\mathbb{F}_2$ Gaussian elimination. The encode → random Clifford → decode → ancilla-check pattern is the Clifford authentication code [Aharonov–Ben-Or–Eban] from the quantum-authentication literature [Barnum et al.]. **Born pinning** is an emulation-level device (deterministic, state-class-bound coins that make simulated measurement outcomes reproducible), not a physical effect: naive canonical-state hashing is invariant under $\mathrm{GL}(P, \mathbb{F}_2)$ generator changes yet fails commuting measurement-order invariance under sequential readout, whereas `affine_flag_born_pin` selects $\arg\min_{x \in A_\psi} (x_\pi \oplus c)_{\mathrm{lex}}$ over the $\mathbb{F}_2$-affine computational-basis support $A_\psi$ (for a fixed coordinate priority $\pi$ and common random mask $c \in \mathbb{F}_2^P$). Unlike explicit-population consistent sampling [Rivest] ($O(2^P)$ over $|A_\psi|$) or minimum-Hamming-weight coset leaders [Borges-Quintana–Borges-Trenard] (NP-hard in general), combining the affine structure of stabilizer states with superincreasing lexicographic order reduces selection to $O(P^3)$ reverse-column RREF, and $O(P^2)$-per-qubit incremental RREF maintenance in `measure_z` keeps an entire $P$-qubit sequential $Z$-measurement trajectory in $O(P^3)$ total time (while non-commuting intermediate operations remain subject to Bell / Kochen–Specker contextuality; see `examples/born_pinning_consistency.py`).
- **`QuantumExpanderSimulator`** — The expander property is not quantified here (no spectral-gap or $t$-design test). An ancilla-zero probability near $2^{-n_{\text{anc}}}$ after a single error is what any well-scrambled state gives.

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

# 2. 144-qubit (16 logical + 128 ancilla) Sp(288, F_2) syndrome simulation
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
```

An optional standalone C++20 + `Eigen` + `pybind11` implementation (including bit-packed NEON stabilizer RREF and multi-core Global Clifford Classical Shadows) is provided in [`cpp/`](./cpp/README.md).

## Origin & Making-Of

Equipoise began as a numerical study of information scrambling and time-reversal recovery (Loschmidt echoes) in quantum spin chains. Moving from `complex128` floating-point arithmetic—where `libm` rounding drift breaks exact unitarity—to the Mersenne Gaussian field $\mathbb{F}_{8191^2}$ ($M_{13} = 2^{13}-1$) exposed a structural sweet spot: a dyadic unit circle of exact order $2^{13} = 8192$ and a unit-quaternion group $\mathrm{SU}(2, \mathbb{F}_{8191^2}) \cong \mathrm{SL}(2, \mathbb{F}_{8191})$ filling $99.963\%$ of $2^{39}$ (`Versor`).

The library was built through more than six rounds of adversarial collaboration between **Gemini 4 Carbon** (design and implementation) and **Opus 5.0/5.5** (independent critique via executable Python counterexample and exhaustive-enumeration scripts). Key milestones—the torus-invariance argument for single-layer $\mathrm{TV}=0$, scaling beyond the statevector RAM wall to 144-qubit Koenig–Smolin stabilizer tableaus, formulating **Born pinning** over canonical RREF classes, and reframing the 3-sphere map as a rejection-free bijection onto a non-abelian finite group—and even the name *Equipoise* itself emerged directly from that back-and-forth.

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

## License

MIT License. See [LICENSE](./LICENSE).
