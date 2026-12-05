# Equipoise

**English** | [日本語](./README.ja.md)

**Equipoise** is a lightweight Python + NumPy library for **exact zero-bias ($\mathrm{TV} = 0$) finite-group sampling**, **rejection-free $\mathrm{SL}(2, \mathbb{F}_{8191})$ group bijections (`Versor`)**, **exact finite-field optical interferometer meshes**, and **stabilizer / statevector syndrome simulation**.

## Core Components

1. **`VersorGroupM13` (`Versor`)** — Rejection-free $O(1)$ bijection between $\{0, \dots, p(p^2-1)-1\}$ ($549{,}554{,}503{,}680$ elements, $99.96338\%$ of $2^{39}$) and the non-abelian finite group $\mathrm{SU}(2, \mathbb{F}_{8191^2}) \cong \mathrm{SL}(2, \mathbb{F}_{8191})$ over the Mersenne prime $M_{13} = 8191 = 2^{13}-1$, exploiting the dyadic unit circle $|U(1, \mathbb{F}_{8191^2})| = 8192 = 2^{13}$ and an $O(1)$ branchless discrete-logarithm lookup table; conversion uses only 13-bit shifts and includes 38↔39-bit serialization and group multiplication / inversion on indices.
2. **`FiniteUnitaryMeshM13`** — Multi-mode Mach–Zehnder Interferometer (MZI) Kac-walk simulator over $U(2, \mathbb{F}_{8191^2})$ with zero floating-point rounding drift ($P_{\text{fail}} = 0$) and Gershgorin-bounded positive-definite density-matrix lifting.
3. **`SymplecticCliffordSimulator`** — Aaronson–Gottesman-style binary symplectic stabilizer simulator ($\mathbb{F}_2^{P \times (2P+1)}$, default $P = 144$ qubits, $5{,}202\text{ B}$ bit-packed) with Koenig–Smolin exact uniform $\mathrm{Sp}(2P, \mathbb{F}_2)$ sampling ($\mathrm{TV} = 0$) and single-pass RREF projective ancilla syndrome measurement (supporting state-class-bound **Born pinning** callbacks).
4. **`QuantumExpanderSimulator`** — Non-Clifford statevector scrambler ($P \le 18$) with 6-state stabilizer ancillas, integer Pauli 1-design twirling, and symmetry-breaking ($U(1)$ and $\mathbb{Z}_2$) 2-qubit XYZ entanglers.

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
```

## Origin & Making-Of

Equipoise began as a numerical study of information scrambling and time-reversal recovery (Loschmidt echoes) in quantum spin chains. Moving from `complex128` floating-point arithmetic—where `libm` rounding drift breaks exact unitarity—to the Mersenne Gaussian field $\mathbb{F}_{8191^2}$ ($M_{13} = 2^{13}-1$) exposed a structural sweet spot: a dyadic unit circle of exact order $2^{13} = 8192$ and a unit-quaternion group $\mathrm{SU}(2, \mathbb{F}_{8191^2}) \cong \mathrm{SL}(2, \mathbb{F}_{8191})$ filling $99.963\%$ of $2^{39}$ (`Versor`).

The library was built through more than six rounds of adversarial collaboration between **Gemini 4 Carbon** (design and implementation) and **Opus 5** (independent critique via executable Python counterexample and exhaustive-enumeration scripts). Key milestones—proving single-layer $\mathrm{TV}=0$ via torus invariance, scaling beyond the statevector RAM wall to 144-qubit Koenig–Smolin stabilizer tableaus, formulating **Born pinning** over canonical RREF classes, and reframing the 3-sphere map as a rejection-free bijection onto a non-abelian finite group—and even the name *Equipoise* itself emerged directly from that back-and-forth.

## References

- S. Aaronson and D. Gottesman, "Improved simulation of stabilizer circuits," *Phys. Rev. A* **70**, 052328 (2004). [doi:10.1103/PhysRevA.70.052328](https://doi.org/10.1103/PhysRevA.70.052328), [arXiv:quant-ph/0406196](https://arxiv.org/abs/quant-ph/0406196)
- R. Koenig and J. A. Smolin, "How to efficiently select an arbitrary Clifford group element," *J. Math. Phys.* **55**, 122202 (2014). [doi:10.1063/1.4903507](https://doi.org/10.1063/1.4903507), [arXiv:1406.2170](https://arxiv.org/abs/1406.2170)

## License

MIT License. See [LICENSE](./LICENSE).
