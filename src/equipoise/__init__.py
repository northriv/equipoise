# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Equipoise: Exact Zero-Bias (TV = 0) Finite-Group Sampling & Quantum Simulation
==============================================================================
"""

from .boson import (
    BoseHubbardChain,
    run_bose_hubbard_mps,
)
from .camps import (
    CL2_ENTANGLING_COSETS,
    CL2_PARITY_EVEN_FERMION_COSETS,
    CL2_U1_NUMBER_CONSERVING_COSETS,
    CliffordAugmentedMPS,
    KitaevMagneticHoneycomb,
    PauliSumTable,
    apply_clifford_gates_statevector,
    build_stabilizer_disentangler,
)
from .fermion import (
    FermionicLatticeModel,
    fermion_monomial_hermitian_pauli_terms,
    run_fermionic_camps,
)
from .impurity import (
    SingleImpurityAndersonChain,
    SpinHalfXXZChain,
    compare_haldane_tll_kondo_s2_profiles,
    render_haldane_tll_kondo_s2_html,
    run_anderson_impurity_camps,
    tll_cft_block_s2_reference,
)
from .kondo import (
    CL2_FERMION_SPIN_FS_COSETS,
    CL2_SPIN_FERMION_SF_COSETS,
    KondoLatticeChain,
    PeriodicAndersonChain,
    build_kondo_hybrid_bond_cosets,
    render_kondo_doniach_pam_html,
    run_kondo_lattice_camps,
    run_periodic_anderson_camps,
)
from .multilayer_hubbard import (
    MultilayerHubbardModel,
    render_multilayer_hubbard_html,
    run_multilayer_hubbard_camps,
)
from .jkgamma import (
    CRYST_TO_CUBIC_MATRIX,
    JKGammaJ3Honeycomb,
    field_cryst_to_cubic,
    run_jkgamma_camps,
    stabilizer_renyi_entropy_exact_statevector,
    stabilizer_renyi_entropy_mps_markov,
    uniaxial_g_tensor_cubic,
)
from .lab import (
    QuantumLatticeModelSpec,
    SolverRefusalError,
    SpinModelSpec,
    analyze_model,
    compare_solvers,
    estimate_resources,
    list_supported_models,
    pauli_commutator_table,
    render_experiment_html,
    run_experiment,
    scan_parameter,
    select_solver,
)
from .clifford import (
    SymplecticCliffordSimulator,
    affine_flag_born_pin,
    canonicalize_stabilizer_rref,
)
from .kitaev import KitaevHoneycombModel, KitaevToricCode, spinor_fock_lift_so4
from .kitaev3d import KitaevHyperhoneycomb3D, KitaevToricCode3D
from .spin1 import (
    LocalHilbertSpace,
    LocalOperatorMPO,
    Spin1HaldaneChain,
    aklt_exact_mps_tensors,
    run_local_dmrg_mps,
    run_spin1_mps,
)
from .statevector import (
    ExchangeSpinSimulator,
    QuantumExpanderSimulator,
    adjacent_gap_ratio,
    kramers_doublet_splittings,
)
from .notebook_kernel import EmbeddedLabKernel
from .stm import (
    JobStoppedError,
    LabRootNode,
    Root,
    RunNode,
    RunSnapshot,
    Snapshot,
    Transaction,
    ValueStmNode,
    bind_run,
    render_stm_tree,
)
from .versor import (
    CIRCLE_ORDER,
    P_MERSENNE,
    SL2_ORDER,
    VERSOR_ORDER,
    FiniteUnitaryMeshM13,
    Versor,
    VersorGroupM13,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "P_MERSENNE",
    "CIRCLE_ORDER",
    "VERSOR_ORDER",
    "SL2_ORDER",
    "Versor",
    "VersorGroupM13",
    "FiniteUnitaryMeshM13",
    "SymplecticCliffordSimulator",
    "affine_flag_born_pin",
    "canonicalize_stabilizer_rref",
    "ExchangeSpinSimulator",
    "QuantumExpanderSimulator",
    "adjacent_gap_ratio",
    "kramers_doublet_splittings",
    "KitaevToricCode",
    "KitaevHoneycombModel",
    "spinor_fock_lift_so4",
    "KitaevToricCode3D",
    "KitaevHyperhoneycomb3D",
    "LocalHilbertSpace",
    "LocalOperatorMPO",
    "Spin1HaldaneChain",
    "aklt_exact_mps_tensors",
    "run_local_dmrg_mps",
    "run_spin1_mps",
    "BoseHubbardChain",
    "run_bose_hubbard_mps",
    "SingleImpurityAndersonChain",
    "SpinHalfXXZChain",
    "run_anderson_impurity_camps",
    "tll_cft_block_s2_reference",
    "compare_haldane_tll_kondo_s2_profiles",
    "render_haldane_tll_kondo_s2_html",
    "CL2_FERMION_SPIN_FS_COSETS",
    "CL2_SPIN_FERMION_SF_COSETS",
    "build_kondo_hybrid_bond_cosets",
    "KondoLatticeChain",
    "PeriodicAndersonChain",
    "run_kondo_lattice_camps",
    "run_periodic_anderson_camps",
    "render_kondo_doniach_pam_html",
    "MultilayerHubbardModel",
    "run_multilayer_hubbard_camps",
    "render_multilayer_hubbard_html",
    "CL2_ENTANGLING_COSETS",
    "CL2_PARITY_EVEN_FERMION_COSETS",
    "CL2_U1_NUMBER_CONSERVING_COSETS",
    "FermionicLatticeModel",
    "fermion_monomial_hermitian_pauli_terms",
    "run_fermionic_camps",
    "QuantumLatticeModelSpec",
    "PauliSumTable",
    "apply_clifford_gates_statevector",
    "build_stabilizer_disentangler",
    "KitaevMagneticHoneycomb",
    "CliffordAugmentedMPS",
    "CRYST_TO_CUBIC_MATRIX",
    "uniaxial_g_tensor_cubic",
    "field_cryst_to_cubic",
    "JKGammaJ3Honeycomb",
    "run_jkgamma_camps",
    "stabilizer_renyi_entropy_exact_statevector",
    "stabilizer_renyi_entropy_mps_markov",
    "SolverRefusalError",
    "SpinModelSpec",
    "list_supported_models",
    "pauli_commutator_table",
    "analyze_model",
    "estimate_resources",
    "select_solver",
    "run_experiment",
    "compare_solvers",
    "scan_parameter",
    "render_experiment_html",
    "JobStoppedError",
    "LabRootNode",
    "Root",
    "RunNode",
    "RunSnapshot",
    "Snapshot",
    "Transaction",
    "ValueStmNode",
    "bind_run",
    "render_stm_tree",
    "EmbeddedLabKernel",
]
