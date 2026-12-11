# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
What a Clifford-augmented matrix-product state (CAMPS) does to the Hamiltonian, printed term by term.

Three cases where the transformed Hamiltonian is short enough to read:

  1. Kondo lattice, decoupled cells: the on-site Kondo exchange becomes diagonal, the Kondo singlet a
     single basis state.
  2. Bilayer Hubbard rung: interlayer hopping becomes diagonal (bonding / antibonding occupations).
  3. Kitaev honeycomb: each conserved flux becomes one qubit.

and one where it is not (case 2 with in-plane hopping and interaction), to show the limit of the idea.

    PYTHONPATH=src python examples/camps_transformed_hamiltonians.py
"""

from __future__ import annotations

import itertools

import numpy as np

from equipoise.camps import KitaevMagneticHoneycomb, PauliSumTable
from equipoise.frames import CliffordFrame
from equipoise.kondo import KondoLatticeChain, run_kondo_lattice_camps
from equipoise.multilayer_hubbard import MultilayerHubbardModel, run_multilayer_hubbard_camps


def restrict(table: PauliSumTable, qubits: set[int]) -> PauliSumTable:
    """Terms of `table` that act only on `qubits`."""
    terms = [(c, [(q, ch) for q, ch in ops]) for c, ops in table.to_terms() if ops and {q for q, _ in ops} <= qubits]
    return PauliSumTable.from_terms(table.num_qubits, terms)


def diagonal_spectrum(table: PauliSumTable, qubits: list[int]) -> dict[float, int]:
    """Energies (with multiplicities) of a table made only of Z operators on `qubits`."""
    out: dict[float, int] = {}
    for zs in itertools.product((1, -1), repeat=len(qubits)):
        val = {q: z for q, z in zip(qubits, zs)}
        e = 0.0
        for c, ops in table.to_terms():
            assert all(ch == "Z" for _, ch in ops), "table is not diagonal"
            e += c * float(np.prod([val[q] for q, _ in ops]))
        out[round(e, 10)] = out.get(round(e, 10), 0) + 1
    return dict(sorted(out.items()))


def show(title: str, before: PauliSumTable, after: PauliSumTable, max_terms: int = 16) -> None:
    print(f"\n--- {title}")
    print("before:\n" + before.format(max_terms=max_terms))
    print("after:\n" + after.format(max_terms=max_terms))


def kondo_cell() -> None:
    print("\n=== 1. Kondo lattice, two decoupled cells (t = 0, J_K = 1); qubits per cell: c_up, c_down, f spin")
    model = KondoLatticeChain(n_sites=2, t=0.0, J_K=1.0)
    res = run_kondo_lattice_camps(model, method="camps", chi_max=8, n_sweeps=6, use_cpp=False)
    h, _ = model.build_pauli_hamiltonian(penalty_weight=0.0)
    frame = CliffordFrame(model.P, [tuple(g) for g in res["clifford_gates"]])
    _, h_t = frame.transform_pauli_table(h)
    print(f"energy {res['energy']:.6f}, largest bond dimension {res['max_bond_dim_used']}, learned gates: {res['clifford_gates']}")
    cell0, cell0_t = restrict(h, {0, 1, 2}), restrict(h_t, {0, 1, 2})
    show("first cell", cell0, cell0_t)
    spec = diagonal_spectrum(cell0_t, [0, 1, 2])
    print(f"the 8 basis states of the cell are eigenstates; energies and multiplicities: {spec}")
    assert spec == {-0.75: 1, 0.0: 4, 0.25: 3}, spec  # singlet, empty / doubly occupied, triplet


def bilayer_rung() -> None:
    print("\n=== 2. Bilayer Hubbard, 2x1x2 cluster; qubits 0, 1: the two layers of one rung (same spin)")
    model = MultilayerHubbardModel(2, 1, 2, t=0.0, t_perp=1.0, U=0.0)
    res = run_multilayer_hubbard_camps(model, method="camps", chi_max=16, n_sweeps=6, use_cpp=False)
    _, h = model.physical_hamiltonian_pauli_table()
    _, h_t = CliffordFrame(model.P, [tuple(g) for g in res["clifford_gates"]]).transform_pauli_table(h)
    print(f"energy {res['energy']:.6f}, largest bond dimension {res['max_bond_dim_used']}")
    show("rung hopping only (t = 0, U = 0), first rung", restrict(h, {0, 1}), restrict(h_t, {0, 1}))

    model = MultilayerHubbardModel(2, 1, 2, t=1.0, t_perp=2.0, U=4.0)
    res = run_multilayer_hubbard_camps(model, method="camps", chi_max=16, n_sweeps=6, use_cpp=False)
    _, h = model.physical_hamiltonian_pauli_table()
    _, h_t = CliffordFrame(model.P, [tuple(g) for g in res["clifford_gates"]]).transform_pauli_table(h)
    longest = max(len(ops) for _, ops in h_t.to_terms())
    print(
        f"\n--- with in-plane hopping and interaction (t = 1, t_perp = 2, U = 4): energy {res['energy']:.6f}, "
        f"largest bond dimension {res['max_bond_dim_used']}; the transformed Hamiltonian has {len(h_t.to_terms())} terms, "
        f"the longest acting on {longest} qubits: no longer readable."
    )


def kitaev_fluxes() -> None:
    print("\n=== 3. Kitaev honeycomb model on a 2x2 torus (8 spins): flux operators")
    model = KitaevMagneticHoneycomb(2, 2)
    gates, _, _ = model.build_flux_disentangler()
    frame = CliffordFrame(model.P, gates)
    w, h = model.plaquette_pauli_table(), model.hamiltonian_pauli_table()
    _, w_t = frame.transform_pauli_table(w)
    _, h_t = frame.transform_pauli_table(h)
    show("the four hexagon flux operators W_p", w, w_t)
    flux_qubits = sorted({q for _, ops in w_t.to_terms() for q, _ in ops})
    only_z = all(ch == "Z" for _, ops in h_t.to_terms() for q, ch in ops if q in flux_qubits)
    print(f"flux qubits: {flux_qubits}; the transformed Hamiltonian touches them only through Z: {only_z}")
    assert only_z


if __name__ == "__main__":
    kondo_cell()
    bilayer_rung()
    kitaev_fluxes()
