# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
cli.py — Standalone Command-Line Interface (`python3 -m equipoise ...` / `equipoise ...`)
for the Equipoise Quantum Spin Laboratory (works directly from terminal/scripts without MCP,
and also provides `equipoise mcp` to launch the stdio MCP JSON-RPC 2.0 server).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from .cross_check import (
    compare_dynamical_solvers,
    compare_finite_t_solvers,
    list_cross_check_suites,
    verify_cross_methods,
)
from .lab import (
    _LAYERS_OF_NAME,
    SolverRefusalError,
    SpinModelSpec,
    _DefaultFloat,
    analyze_model,
    compare_solvers,
    estimate_resources,
    list_supported_models,
    render_experiment_html,
    run_experiment,
    scan_parameter,
)
from .mcp_server import serve_stdio


def _parse_vec3(raw: str) -> List[float]:
    parts = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"Expected 3 comma-separated floats 'x,y,z', got {raw!r}")
    return parts


def _parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_float_list(raw: str) -> List[float]:
    parts = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if len(parts) < 2:
        raise argparse.ArgumentTypeError(f"Expected >= 2 comma-separated floats, got {raw!r}")
    return parts


def _parse_one_or_more_floats(raw: str) -> List[float]:
    parts = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if len(parts) < 1:
        raise argparse.ArgumentTypeError(f"Expected >= 1 comma-separated float(s), got {raw!r}")
    return parts


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--spec", type=str, default=None, help="Load base SpinModelSpec from a JSON file")
    p.add_argument("--model", type=str, default=None, help="Model family (e.g. jkgamma_j3, kitaev_heisenberg, kitaev_honeycomb, toric_code_2d, heisenberg_xyz_chain, hyperhoneycomb_3d)")
    p.add_argument("--l1", type=int, default=None, help="Lattice length l1 (default 3)")
    p.add_argument("--l2", type=int, default=None, help="Lattice circumference l2 (default 3)")
    p.add_argument("--l3", type=int, default=None, help="3D lattice length l3 (default 2)")
    p.add_argument("--spins", type=int, default=None, help="Spin count P for 1D heisenberg_xyz_chain")
    p.add_argument("--boundary", type=str, choices=["cylinder", "torus", "periodic", "open"], default=None, help="Boundary preset: cylinder=(open,periodic), torus/periodic=(periodic,periodic), open=(open,open)")
    p.add_argument("--J", type=float, default=None, help="Isotropic Heisenberg exchange J (S = sigma/2)")
    p.add_argument("--K", type=float, default=None, help="Kitaev exchange K (K > 0 AFM, K < 0 FM; S = sigma/2)")
    p.add_argument("--Kx", type=float, default=None)
    p.add_argument("--Ky", type=float, default=None)
    p.add_argument("--Kz", type=float, default=None)
    p.add_argument("--Gamma", type=float, default=None, help="Off-diagonal symmetric Gamma coupling")
    p.add_argument("--J3", type=float, default=None, help="Third-neighbor Heisenberg coupling J3")
    p.add_argument("--kappa", type=float, default=None, help="3-spin chiral Kitaev coupling kappa")
    p.add_argument("--Jx", type=float, default=None)
    p.add_argument("--Jy", type=float, default=None)
    p.add_argument("--Jz", type=float, default=None)
    p.add_argument("--Dm", type=_parse_vec3, default=None, help="1D Dzyaloshinskii-Moriya vector Dx,Dy,Dz")
    p.add_argument("--Je", type=float, default=None)
    p.add_argument("--Jm", type=float, default=None)
    p.add_argument("--hx-toric", type=float, default=None)
    p.add_argument("--hz-toric", type=float, default=None)
    p.add_argument("--h111", type=float, default=None, help="Out-of-plane [111] || c* field amplitude")
    p.add_argument("--B-cubic", type=_parse_vec3, default=None, help="Cubic field Bx,By,Bz")
    p.add_argument("--B-cryst", type=_parse_vec3, default=None, help="Crystallographic field Ba,Bb,Bc*")
    p.add_argument("--g-ab", type=float, default=None, help="In-plane g-factor")
    p.add_argument("--g-c", type=float, default=None, help="Out-of-plane c* g-factor")
    p.add_argument("--sites", "--n-sites", dest="sites", type=int, default=None, help="Number of lattice sites L for 1D chains / Anderson impurity models")
    p.add_argument("--t", type=float, default=None, help="Nearest-neighbor fermion hopping t (leg hopping in hubbard_2d)")
    p.add_argument("--t-perp", type=float, default=None, help="Transverse rung fermion hopping t_perp for hubbard_2d (defaults to t)")
    p.add_argument("--t-prime", type=float, default=None, help="Next-nearest-neighbor / plaquette diagonal fermion hopping t'")
    p.add_argument("--U", type=float, default=None, help="On-site Hubbard interaction U (U < 0 attractive pairing, U > 0 repulsive)")
    p.add_argument("--V", type=float, default=None, help="Nearest-neighbor density interaction V")
    p.add_argument("--V-prime", type=float, default=None, help="Next-nearest-neighbor density interaction V'")
    p.add_argument("--n-up", type=int, default=None, help="Canonical spin-up electron count N_up (hubbard_1d / hubbard_2d)")
    p.add_argument("--n-down", type=int, default=None, help="Canonical spin-down electron count N_down (hubbard_1d / hubbard_2d)")
    p.add_argument("--n-elec", type=int, default=None, help="Total canonical fermion count N_elec")
    p.add_argument("--beta-bq", "--beta", dest="beta_bq", type=float, default=None, help="Spin-1 biquadratic coupling ratio beta_bq in J[S_i.S_j + beta_bq (S_i.S_j)^2] (1/3 = AKLT point)")
    p.add_argument("--D", dest="D_aniso", type=float, default=None, help="Spin-1 single-ion anisotropy D in D sum_i (S_i^z)^2")
    p.add_argument("--sz-target", type=int, default=None, help="Target total S_tot^z sector for Spin-1 chain (default 0)")
    p.add_argument("--n-max", type=int, default=None, help="Bosonic Fock truncation n_max >= 1 (d = n_max + 1; 1 = hard-core XXZ/Tonks-Girardeau, default 3)")
    p.add_argument("--n-bosons", type=int, default=None, help="Canonical total boson count N_bosons for bose_hubbard_1d (default: L for n_max>=2, L//2 for n_max=1)")
    p.add_argument("--mu", type=float, default=None, help="Chemical potential mu in -mu sum_i n_i for bose_hubbard_1d / bath mu in anderson_impurity_1d")
    p.add_argument("--V-hyb", dest="V_hyb", type=float, default=None, help="Impurity-bath hybridization V_hyb for anderson_impurity_1d (default 0.5)")
    p.add_argument("--eps-f", dest="eps_f", type=float, default=None, help="Impurity orbital level eps_f for anderson_impurity_1d (defaults to symmetric -U/2)")
    p.add_argument("--U-bath", dest="U_bath", type=float, default=None, help="Conduction-bath Hubbard interaction U_bath for correlated TLL bath in anderson_impurity_1d")
    p.add_argument("--hz-imp", dest="hz_imp", type=float, default=None, help="Local Zeeman field hz_imp on the impurity site in anderson_impurity_1d")
    p.add_argument("--vacancy-sites", dest="vacancy_sites", type=_parse_int_list, default=None, help="Comma-separated non-magnetic vacancy site indices (e.g. 0) for spin1_haldane_chain / heisenberg_xyz_chain")
    p.add_argument("--impurity-site", dest="impurity_site", type=int, default=None, help="Potential-impurity / vacancy site index for hubbard_1d, hubbard_2d, or tv_chain_1d")
    p.add_argument("--V-imp", dest="V_imp", type=float, default=None, help="On-site impurity potential V_imp * n_{imp} (V_imp >> t models a non-magnetic site vacancy)")
    p.add_argument("--J-K", "--jk", dest="J_K", type=float, default=None, help="Local Kondo exchange J_K in J_K sum_i s_{c,i}.S_{f,i} for kondo_lattice_1d (default 2.0)")
    p.add_argument("--J-H", "--jh", dest="J_H", type=float, default=None, help="Inter-site f-f Heisenberg RKKY/superexchange J_H in J_H sum_<ij> S_{f,i}.S_{f,j} for kondo_lattice_1d")
    p.add_argument("--U-c", dest="U_c", type=float, default=None, help="Conduction-band Hubbard repulsion U_c for kondo_lattice_1d")
    p.add_argument("--t-f", dest="t_f", type=float, default=None, help="Direct f-orbital hopping t_f for periodic_anderson_1d")
    p.add_argument("--two-sz", dest="two_sz", type=int, default=None, help="Integer 2*S_tot^z spin sector (supports half-integer S_tot^z via odd two_sz) for kondo_lattice_1d")
    p.add_argument("--eta", "--spectral-eta", dest="spectral_eta", type=float, default=None, help="Lorentzian spectral broadening eta for anderson_impurity_1d / periodic_anderson_1d (default 0.12)")
    p.add_argument("--layers", "--n-layers", dest="n_layers", type=int, default=None, help="Vertical layer count L_z (2 = bilayer, 3 = trilayer) for multilayer_hubbard_2d")
    p.add_argument("--J-perp", dest="J_perp", type=float, default=None, help="Interlayer vertical Heisenberg superexchange J_perp in J_perp S_{r,l}.S_{r,l+1} for multilayer_hubbard_2d")
    p.add_argument("--V-perp", dest="V_perp", type=float, default=None, help="Interlayer vertical density repulsion V_perp in V_perp n_{r,l} n_{r,l+1} for multilayer_hubbard_2d")
    p.add_argument("--V-intra", dest="V_intra", type=float, default=None, help="Intralayer nearest-neighbor density repulsion V_intra for multilayer_hubbard_2d")
    p.add_argument("--delta-eps-inner", dest="delta_eps_inner", type=float, default=None, help="Inner-plane vs outer-plane potential offset delta_eps_inner = eps_IP - eps_OP for trilayer+ multilayer_hubbard_2d")
    p.add_argument("--J-prime", "--j-prime", dest="J_prime", type=float, default=None, help="Orthogonal intradimer exchange J' for shastry_sutherland_2d (or NNN J2 on triangular_2d)")
    p.add_argument("--Jz-prime", dest="Jz_prime", type=float, default=None, help="Axial intradimer exchange Jz' for shastry_sutherland_2d")
    p.add_argument("--cluster-preset", dest="cluster_preset", type=str, default=None, help="Tilted cluster preset (e.g. bernu_12, bernu_21 for triangular_2d)")
    p.add_argument("--pinning-field", dest="pinning_field", type=float, default=None, help="Infinitesimal sublattice symmetry-breaking z-field for superlattice plateau states")
    p.add_argument("--hz", type=float, default=None, help="Longitudinal Zeeman field hz along z")
    p.add_argument("--hx", type=float, default=None, help="Transverse Zeeman field hx along x")
    p.add_argument("--json", action="store_true", help="Print machine-readable JSON to stdout")


def _build_spec_from_args(args: argparse.Namespace) -> SpinModelSpec:
    base: Dict[str, Any] = {}
    if args.spec:
        raw = json.loads(pathlib.Path(args.spec).read_text(encoding="utf-8"))
        base.update(raw.get("spec", raw))
    overrides = {
        "family": args.model,
        "l1": args.l1,
        "l2": args.l2,
        "l3": args.l3,
        "num_spins": args.spins,
        "boundary": args.boundary,
        "J": args.J,
        "K": args.K,
        "Kx": args.Kx,
        "Ky": args.Ky,
        "Kz": args.Kz,
        "Gamma": args.Gamma,
        "J3": args.J3,
        "kappa": args.kappa,
        "Jx": args.Jx,
        "Jy": args.Jy,
        "Jz": args.Jz,
        "Dm": args.Dm,
        "Je": args.Je,
        "Jm": args.Jm,
        "hx_toric": args.hx_toric,
        "hz_toric": args.hz_toric,
        "h111": args.h111,
        "B_cubic": args.B_cubic,
        "B_cryst": args.B_cryst,
        "g_ab": args.g_ab,
        "g_c": args.g_c,
        "n_sites": args.sites,
        "t": args.t,
        "t_perp": args.t_perp,
        "t_prime": args.t_prime,
        "U": args.U,
        "V": args.V,
        "V_prime": args.V_prime,
        "n_up": args.n_up,
        "n_down": args.n_down,
        "n_elec": args.n_elec,
        "beta_bq": args.beta_bq,
        "D_aniso": args.D_aniso,
        "sz_target": args.sz_target,
        "n_max": args.n_max,
        "n_bosons": args.n_bosons,
        "mu": args.mu,
        "V_hyb": args.V_hyb,
        "eps_f": args.eps_f,
        "U_bath": args.U_bath,
        "hz_imp": args.hz_imp,
        "vacancy_sites": args.vacancy_sites,
        "impurity_site": args.impurity_site,
        "V_imp": args.V_imp,
        "J_K": args.J_K,
        "J_H": args.J_H,
        "U_c": args.U_c,
        "t_f": args.t_f,
        "two_sz": args.two_sz,
        "spectral_eta": args.spectral_eta,
        "n_layers": args.n_layers,
        "J_perp": args.J_perp,
        "V_perp": args.V_perp,
        "V_intra": args.V_intra,
        "delta_eps_inner": args.delta_eps_inner,
        "J_prime": args.J_prime,
        "Jz_prime": args.Jz_prime,
        "cluster_preset": args.cluster_preset,
        "pinning_field": args.pinning_field,
        "hz": args.hz,
        "hx": args.hx,
    }
    flags = {k: v for k, v in overrides.items() if v is not None}
    second_names = {  # a flag replaces what the file says under another name
        "family": ("model",), "J": ("J_dimer",), "Jz": ("Jz_dimer",), "J_prime": ("J_inter",), "Jz_prime": ("Jz_inter",),
        "D_aniso": ("D",), "beta_bq": ("beta",), "spectral_eta": ("eta",), "n_layers": ("layers",),
        "boundary": ("bc_x", "bc_y"), "B_cubic": ("hx", "hz"),
        "two_sz": ("sz_target",), "sz_target": ("two_sz",), "n_sites": ("num_spins",), "num_spins": ("n_sites",),
    }  # fmt: skip
    if _LAYERS_OF_NAME.get(str(args.model).strip().lower().replace("-", "_")) is not None:
        second_names["family"] = ("model", "n_layers", "layers")
    for other in {name for k in flags for name in second_names.get(k, ())} - set(flags):
        base.pop(other, None)
    if base.get("B_cubic") is not None:  # `hx` and `hz` are names of two of its components
        base["B_cubic"] = [flags.get(name, b) for name, b in zip(("hx", None, "hz"), base["B_cubic"])]
    base.update(flags)
    meta = base.get("metadata")
    if isinstance(meta, Mapping) and "explicit_keys" in meta:  # a saved file: the flags are given, also where they change nothing
        base["metadata"] = {**meta, "explicit_keys": sorted({*meta["explicit_keys"], *flags})}
    return SpinModelSpec.from_dict(base)


def _save_outputs(payload: Dict[str, Any], json_out: str | None, html_out: str | None, *, quiet: bool = False) -> None:
    if json_out:
        jp = pathlib.Path(json_out).expanduser().resolve()
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        if not quiet:
            print(f"Saved JSON: {jp}")
    if html_out and payload.get("eligible", True):
        hp = pathlib.Path(html_out).expanduser().resolve()
        hp.parent.mkdir(parents=True, exist_ok=True)
        hp.write_text(render_experiment_html(payload), encoding="utf-8")
        if not quiet:
            print(f"Saved Interactive HTML: {hp}")


def _print_ground_state_warnings(labelled_observables: Iterable[Tuple[str, Mapping[str, Any] | None]]) -> None:
    """One line per ground-state warning, with the solvers or scan points that gave it."""
    where: Dict[str, List[str]] = {}
    for label, obs in labelled_observables:
        if obs and obs.get("ground_state_warning"):
            where.setdefault(str(obs["ground_state_warning"]), []).append(label)
    for text, labels in where.items():
        print(f"  WARNING [{', '.join(labels)}]: {text}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="equipoise",
        description="Equipoise Quantum Spin Laboratory — Standalone CLI & MCP Server",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. models
    p_mod = sub.add_parser("models", help="List supported spin-1/2 model families and solver rules")
    p_mod.add_argument("--json", action="store_true", help="Print JSON")

    # 2. analyze
    p_ana = sub.add_parser("analyze", help="Analyze Hamiltonian symmetries, commutators [H, W_p], Klein duals, and eligible solvers")
    _add_model_args(p_ana)

    # 3. estimate
    p_est = sub.add_parser("estimate", help="Estimate RAM and runtime for a model and solver")
    _add_model_args(p_est)
    p_est.add_argument("--solver", type=str, default="auto")
    p_est.add_argument("--chi", type=int, default=24)
    p_est.add_argument("--sweeps", type=int, default=10)

    # 4. run
    p_run = sub.add_parser("run", help="Run an exact or variational calculation with ValidationCertificate")
    _add_model_args(p_run)
    p_run.add_argument("--solver", type=str, default="auto", help="auto, ed, camps, mps, free_majorana, majorana_qmc, stabilizer")
    p_run.add_argument("--temperature", type=float, default=0.0, help="Temperature T (T > 0 selects sign-free Majorana QMC when eligible)")
    p_run.add_argument("--temperatures", type=_parse_float_list, default=None, help="Explicit comma-separated T list for Majorana QMC")
    p_run.add_argument("--chi", type=int, default=24, help="Max MPS bond dimension chi_max")
    p_run.add_argument("--sweeps", type=int, default=10, help="DMRG/CAMPS or QMC sweeps")
    p_run.add_argument("--trials", type=int, default=2, help="Independent variational initial states")
    p_run.add_argument("--no-gap", action="store_true", help="Skip first-excited gap calculation")
    p_run.add_argument("--magic", action="store_true", help="Evaluate Stabilizer Renyi Entropy M_2")
    p_run.add_argument("--no-cpp", action="store_true", help="Force pure-Python + NumPy execution")
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--json-out", type=str, default=None)
    p_run.add_argument("--html-out", type=str, default=None)

    # 5. compare
    p_cmp = sub.add_parser("compare", help="Compare solvers (e.g. ed,camps,mps) head-to-head on the same Hamiltonian")
    _add_model_args(p_cmp)
    p_cmp.add_argument("--solvers", type=str, default="ed,camps,mps", help="Comma-separated solver list")
    p_cmp.add_argument("--chi", type=int, default=24)
    p_cmp.add_argument("--sweeps", type=int, default=10)
    p_cmp.add_argument("--trials", type=int, default=2)
    p_cmp.add_argument("--gap", action="store_true")
    p_cmp.add_argument("--magic", action="store_true")
    p_cmp.add_argument("--no-cpp", action="store_true")
    p_cmp.add_argument("--seed", type=int, default=42)
    p_cmp.add_argument("--json-out", type=str, default=None)
    p_cmp.add_argument("--html-out", type=str, default=None)

    # 6. scan
    p_scn = sub.add_parser("scan", help="Sweep a 1D parameter (J, K, Gamma, J3, h111, Bx, Ba, ...) and export report")
    _add_model_args(p_scn)
    p_scn.add_argument("--param", type=str, required=True, help="Parameter to sweep (e.g. J, h111, Gamma, Ba)")
    p_scn.add_argument("--values", type=_parse_float_list, required=True, help="Comma-separated parameter values (use --values=-3.0,0.0,3.0 for negative start)")
    p_scn.add_argument("--solvers", type=str, default="auto", help="Comma-separated solver list (e.g. ed,camps)")
    p_scn.add_argument("--chi", type=int, default=24)
    p_scn.add_argument("--sweeps", type=int, default=10)
    p_scn.add_argument("--trials", type=int, default=2)
    p_scn.add_argument("--no-gap", action="store_true")
    p_scn.add_argument("--magic", action="store_true")
    p_scn.add_argument("--no-cpp", action="store_true")
    p_scn.add_argument("--seed", type=int, default=42)
    p_scn.add_argument("--json-out", type=str, default=None)
    p_scn.add_argument("--html-out", type=str, default=None)

    # 7. verify (21-domain built-in cross-method verification suite)
    p_ver = sub.add_parser(
        "verify",
        help="Run built-in 21-domain multi-method cross-verification suites (ED / CAMPS / Majorana / QMC / TFD / TPQ / MaxEnt / Nevanlinna / RIXS / Raman)",
    )
    p_ver.add_argument(
        "--suite",
        type=str,
        default="all",
        help="Comma-separated suite names or aliases (default 'all'; e.g. 'kitaev,thermo,dynamics,spin_ice,tpq,continuation,rixs')",
    )
    p_ver.add_argument("--list", action="store_true", help="List available cross-verification suites and exit")
    p_ver.add_argument("--seed", type=int, default=42)
    p_ver.add_argument("--json", action="store_true", help="Print machine-readable JSON to stdout")
    p_ver.add_argument("--json-out", type=str, default=None, help="Optional JSON output file path")
    p_ver.add_argument(
        "--graph",
        type=str,
        default=None,
        help="Write the verification map (which module is checked against what): .svg, or .html for the explorer page",
    )
    p_ver.add_argument("--graph-lang", type=str, default="en", choices=("en", "ja"), help="Language of the SVG map")
    p_ver.add_argument(
        "--from-json",
        type=str,
        default=None,
        help="Draw --graph from a saved `verify --json-out` report instead of running the suites",
    )

    # 8. compare-thermo (ad-hoc multi-method finite-T thermodynamics cross-check)
    p_cth = sub.add_parser(
        "compare-thermo",
        help="Compare finite-T solvers (exact_full, sector_exact, free_xx_exact, purification, ftlm, tpq, metts, majorana_qmc) on one model",
    )
    _add_model_args(p_cth)
    p_cth.add_argument(
        "--temperatures",
        type=_parse_one_or_more_floats,
        default=[8.0, 25.0, 80.0],
        help="Comma-separated temperatures in K (default 8.0,25.0,80.0)",
    )
    p_cth.add_argument(
        "--solvers",
        type=str,
        default="auto",
        help="Comma-separated finite-T solver list or 'auto' / 'all'",
    )
    p_cth.add_argument("--chi", type=int, default=16, help="Max MPS bond dimension for purification/metts")
    p_cth.add_argument("--ftlm-samples", type=int, default=28, help="Stochastic FTLM samples")
    p_cth.add_argument("--metts-samples", type=int, default=20, help="METTS Markov samples")
    p_cth.add_argument("--tol", type=float, default=2.5e-2, help="Energy discrepancy tolerance in meV/site")
    p_cth.add_argument("--no-susceptibility", action="store_true", help="Skip Kubo chi_zz(T) comparison")
    p_cth.add_argument("--seed", type=int, default=42)
    p_cth.add_argument("--json-out", type=str, default=None)

    # 9. compare-dynamics (ad-hoc exact Lehmann vs Barthel TFD S(q,w;T) & NMR 1/T1 cross-check)
    p_cdy = sub.add_parser(
        "compare-dynamics",
        help="Compare exact full-spectrum Lehmann 3x3 S(q,w;T) vs Barthel TFD real-time MPS & Moriya NMR 1/T1",
    )
    _add_model_args(p_cdy)
    p_cdy.add_argument(
        "--temperatures",
        type=_parse_one_or_more_floats,
        default=[8.0],
        help="Comma-separated temperatures in K (default 8.0)",
    )
    p_cdy.add_argument("--t-max", dest="t_max", type=float, default=_DefaultFloat(6.0), help="Max real-time horizon in meV^-1 (default 6 for couplings J up to 1 meV, 6 / J above)")
    p_cdy.add_argument("--dt", type=float, default=_DefaultFloat(0.08), help="Real-time step in meV^-1 (default 0.08 for couplings J up to 1 meV, 0.08 / J above)")
    p_cdy.add_argument("--broadening", type=float, default=None, help="Gaussian/Lorentzian broadening eta in meV (default 0.28 for couplings J up to 1 meV, 0.28 J above)")
    p_cdy.add_argument("--chi-cool", type=int, default=24, help="TFD imaginary-time cooling bond dimension")
    p_cdy.add_argument("--chi-dyn", type=int, default=32, help="Barthel real-time evolution bond dimension")
    p_cdy.add_argument("--isotope", type=str, default="63Cu", help="NMR nuclear isotope for Moriya 1/T1 check")
    p_cdy.add_argument("--hyperfine", type=float, default=1.0, help="Hyperfine coupling A_hf in T / mu_B")
    p_cdy.add_argument("--no-cpp", action="store_true", help="Force pure-Python execution")
    p_cdy.add_argument("--json-out", type=str, default=None)

    # 10. mcp
    p_mcp = sub.add_parser("mcp", help="Run the KAME-style embedded-kernel & .ipynb stdio MCP JSON-RPC 2.0 server")
    p_mcp.add_argument("--notebook", type=str, default=None, help="Bind to a specific .ipynb notebook path on disk")
    p_mcp.add_argument("--workspace", type=str, default=None, help="Workspace directory for relative notebook/plot paths")
    p_mcp.add_argument("--zmq-kernel", action="store_true", help="Publish an ipykernel ZMQ connection file when ipykernel is installed")
    p_mcp.add_argument("--connection-file", type=str, default=None, help="Optional explicit ZMQ connection file path")

    # 11. spin-ice (3D Pyrochlore Dipolar Spin-Ice Deterministic CMC & Probes)
    p_si = sub.add_parser(
        "spin-ice",
        help="Run 3D pyrochlore dipolar spin-ice deterministic CMC (thermodynamics, chi(T), local fields, 17O NMR, pinch points, 3D FFT)",
    )
    p_si.add_argument("--preset", type=str, default="dy2ti2o7", help="Material preset (dy2ti2o7, dy2ti2o7_gdsm, ho2ti2o7, nn_spin_ice, custom)")
    p_si.add_argument("--lx", type=int, default=2, help="Supercell size Lx (N = 16 Lx Ly Lz)")
    p_si.add_argument("--ly", type=int, default=None, help="Supercell size Ly (default Lx)")
    p_si.add_argument("--lz", type=int, default=None, help="Supercell size Lz (default Lx)")
    p_si.add_argument("--J1", dest="j1", type=float, default=None, help="Override nearest-neighbor J_global_K [K]")
    p_si.add_argument("--J2", dest="j2", type=float, default=None, help="2nd-neighbor J2_global_K [K]")
    p_si.add_argument("--J3a", dest="j3a", type=float, default=None, help="3rd-neighbor J3a_global_K [K]")
    p_si.add_argument("--J3b", dest="j3b", type=float, default=None, help="3rd-neighbor J3b_global_K [K]")
    p_si.add_argument("--D-dipolar", dest="d_dipolar", type=float, default=None, help="Override dipolar coupling D_dipolar_K [K]")
    p_si.add_argument("--demag", type=str, default="0.0", help="Demagnetization factor: scalar (e.g. 0.0, 0.3333333333333333) or Nx,Ny,Nz")
    p_si.add_argument("--field", type=str, default="0,0,0", help="External magnetic field Bx,By,Bz [T]")
    p_si.add_argument("--temperatures", type=_parse_one_or_more_floats, default=None, help="Explicit comma-separated temperatures [K]")
    p_si.add_argument("--t-max", dest="t_max", type=float, default=20.0, help="Max temperature [K] for geometric ladder")
    p_si.add_argument("--t-min", dest="t_min", type=float, default=0.3, help="Min temperature [K] for geometric ladder")
    p_si.add_argument("--n-temp", dest="n_temp", type=int, default=16, help="Number of temperatures in geometric ladder")
    p_si.add_argument("--n-therm", dest="n_therm", type=int, default=300, help="Thermalization sweeps per replica")
    p_si.add_argument("--n-meas", dest="n_meas", type=int, default=900, help="Measurement sweeps per replica")
    p_si.add_argument("--chunk-sweeps", dest="chunk_sweeps", type=int, default=10, help="Sweeps per parallel-tempering chunk")
    p_si.add_argument("--loop-moves", dest="loop_moves", type=int, default=4, help="Short-loop worm attempts per sweep")
    p_si.add_argument("--no-loops", action="store_true", help="Disable short-loop worm updates")
    p_si.add_argument("--no-bkl", action="store_true", help="Disable low-T BKL rejection-free jumps")
    p_si.add_argument("--snapshots", type=int, default=0, help="Record up to N snapshots per T (sets stride automatically)")
    p_si.add_argument("--local-field-site", type=str, default=None, help="Evaluate 3D-FFT local fields at site (b_site, tet_center, bridging_48f, a_site)")
    p_si.add_argument("--nmr-17o", action="store_true", help="Run 17O NMR simulation on the configured model")
    p_si.add_argument("--pinch-points", action="store_true", help="Compute [hhl] diffuse neutron-scattering pinch-point map")
    p_si.add_argument("--fft3d", action="store_true", help="Compute 3D FFT magnetic structure factor S_perp(Q)")
    p_si.add_argument("--checkpoint-in", type=str, default=None, help="Warm-start initial_sigmas from a .npz checkpoint")
    p_si.add_argument("--checkpoint-out", type=str, default=None, help="Save final replica spin configurations to a .npz checkpoint")
    p_si.add_argument("--no-cpp", action="store_true", help="Force pure-Python + NumPy execution")
    p_si.add_argument("--seed", type=int, default=42)
    p_si.add_argument("--json", action="store_true", help="Print machine-readable JSON to stdout")
    p_si.add_argument("--json-out", type=str, default=None)
    p_si.add_argument("--html-out", type=str, default=None, help="Write the static interactive spin-ice page (it does not contain the results of this run)")

    args = parser.parse_args(argv)

    if args.cmd == "mcp":
        serve_stdio(
            workspace_dir=args.workspace,
            notebook_path=args.notebook,
            enable_zmq_kernel=bool(args.zmq_kernel),
            zmq_connection_file=args.connection_file,
        )
        return 0

    if args.cmd == "models":
        mods = list_supported_models()
        if args.json:
            print(json.dumps(mods, indent=2, ensure_ascii=False))
        else:
            for m in mods:
                print(f"- {m['family']} (aliases: {', '.join(m['aliases'])})")
                print(f"    Geometry   : {m['geometry']}")
                print(f"    Hamiltonian: {m['hamiltonian']}")
                print(f"    Solvers    : {', '.join(m['native_solvers'])}")
        return 0

    if args.cmd == "verify":
        if args.list:
            suites_meta = list_cross_check_suites()
            if args.json:
                print(json.dumps(suites_meta, indent=2, ensure_ascii=False))
            else:
                for sm in suites_meta:
                    print(f"- {sm['suite']:<30s}: {sm['description']}")
            return 0
        if args.from_json:
            payload = json.loads(pathlib.Path(args.from_json).expanduser().read_text(encoding="utf-8"))
            all_passed = bool(payload.get("all_passed"))
        else:
            rep = verify_cross_methods(args.suite, seed=args.seed, raise_on_failure=False)
            payload = rep.to_dict()
            all_passed = rep.all_passed
            _save_outputs(payload, args.json_out, None, quiet=args.json)
            if args.json:
                print(json.dumps(payload, indent=2, ensure_ascii=False))
            else:
                print(rep.format_table())
        if args.graph:
            from .verification_map import render_verification_map_html, render_verification_map_svg

            gp = pathlib.Path(args.graph).expanduser().resolve()
            gp.parent.mkdir(parents=True, exist_ok=True)
            if gp.suffix.lower() == ".html":
                gp.write_text(render_verification_map_html(payload), encoding="utf-8")
            else:
                gp.write_text(render_verification_map_svg(payload, lang=args.graph_lang), encoding="utf-8")
            if not args.json:
                print(f"Saved verification map: {gp}")
        return 0 if all_passed else 2

    if args.cmd == "spin-ice":
        import numpy as _np
        from .spin_ice import (
            PyrochloreSpinIceModel,
            load_spin_ice_checkpoint,
            render_lswt_spin_ice_html,
            save_spin_ice_checkpoint,
            simulate_spin_ice_17o_nmr,
        )

        demag_toks = [float(x.strip()) for x in str(args.demag).split(",") if x.strip()]
        if len(demag_toks) == 1:
            demag_val: float | list[float] = demag_toks[0]
        elif len(demag_toks) == 3:
            demag_val = demag_toks
        else:
            raise SystemExit("--demag must be a single float or 3 comma-separated floats (Nx,Ny,Nz).")

        field_toks = [float(x.strip()) for x in str(args.field).split(",") if x.strip()]
        if len(field_toks) != 3:
            raise SystemExit("--field must have 3 comma-separated floats (Bx,By,Bz).")

        preset_arg = None if str(args.preset).strip().lower() in ("", "none", "custom") else str(args.preset)
        mod_kwargs: dict[str, Any] = {
            "lx": int(args.lx),
            "ly": args.ly,
            "lz": args.lz,
            "material_preset": preset_arg,
            "demag_factor": demag_val,
            "field_tesla": field_toks,
        }
        if args.j1 is not None:
            mod_kwargs["J_global_K"] = float(args.j1)
        if args.j2 is not None:
            mod_kwargs["J2_global_K"] = float(args.j2)
        if args.j3a is not None:
            mod_kwargs["J3a_global_K"] = float(args.j3a)
        if args.j3b is not None:
            mod_kwargs["J3b_global_K"] = float(args.j3b)
        if args.d_dipolar is not None:
            mod_kwargs["D_dipolar_K"] = float(args.d_dipolar)

        model = PyrochloreSpinIceModel(**mod_kwargs)

        if args.temperatures is not None:
            t_grid = [float(t) for t in args.temperatures]
        else:
            t_grid = _np.geomspace(float(args.t_max), float(args.t_min), max(1, int(args.n_temp))).tolist()

        init_sig = None
        if args.checkpoint_in:
            ckpt = load_spin_ice_checkpoint(args.checkpoint_in)
            init_sig = ckpt["final_sigmas_all_T"]
            box_ckpt = tuple(int(x) for x in ckpt["metadata"]["supercell"])
            if box_ckpt != (model.lx, model.ly, model.lz):
                raise SystemExit(
                    f"--checkpoint-in holds a {box_ckpt} supercell, this run is {(model.lx, model.ly, model.lz)}."
                )

        snap_stride = 0
        max_snaps = 0
        if int(args.snapshots) > 0:
            max_snaps = int(args.snapshots)
            snap_stride = max(1, int(args.n_meas) // max_snaps)

        res = model.run_cmc(
            t_grid,
            n_therm=int(args.n_therm),
            n_meas=int(args.n_meas),
            chunk_sweeps=int(args.chunk_sweeps),
            loop_moves_per_sweep=int(args.loop_moves),
            enable_loop_updates=not bool(args.no_loops),
            enable_bkl_low_t=not bool(args.no_bkl),
            snapshot_stride=snap_stride,
            max_snapshots_per_T=max_snaps,
            initial_sigmas=init_sig,
            use_cpp=not bool(args.no_cpp),
            seed=int(args.seed),
        )

        if args.checkpoint_out:
            save_spin_ice_checkpoint(args.checkpoint_out, model, res)

        extras: dict[str, Any] = {}
        if args.local_field_site:
            lf = model.compute_local_fields(res, site=str(args.local_field_site))
            extras["local_fields"] = {
                "site": lf["site"],
                "n_sites": lf["n_sites"],
                "n_snapshots": lf["n_snapshots"],
                "mean_field_magnitude_T": lf["mean_field_magnitude_T"],
                "std_field_magnitude_T": lf["std_field_magnitude_T"],
            }
        if args.pinch_points:
            extras["pinch_points"] = model.compute_hhl_pinch_point_map(res, n_grid=25)
        if args.fft3d:
            f3 = model.compute_3d_fft_structure_factor(res, q_zones=1)
            extras["fft3d_summary"] = {
                "shape": list(f3["s_perp_3d"].shape),
                "n_snapshots": f3["n_snapshots"],
                "max_s_perp": float(_np.max(f3["s_perp_3d"])),
            }
        if args.nmr_17o:
            t_nmr = sorted(set([float(res["temperatures_K"][-1]), float(res["temperatures_K"][0])]))
            extras["nmr_17o"] = simulate_spin_ice_17o_nmr(
                model,
                temperatures_K=t_nmr,
                n_therm=min(200, int(args.n_therm)),
                n_meas=min(400, int(args.n_meas)),
                n_snapshots_per_T=12,
                demag_factor=demag_val,
                use_cpp=not bool(args.no_cpp),
                seed=int(args.seed),
            )

        json_payload: dict[str, Any] = {
            k: v
            for k, v in res.items()
            if k not in ("spin_corr_low_T", "final_sigmas_all_T", "sampled_sigmas_per_T")
        }
        if extras:
            json_payload.update(extras)

        if args.json_out:
            jp = pathlib.Path(args.json_out).expanduser().resolve()
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False), encoding="utf-8")
            if not args.json:
                print(f"Saved JSON report: {jp}")
        if args.html_out:
            render_lswt_spin_ice_html(args.html_out)
            if not args.json:
                print(f"Saved HTML explorer: {pathlib.Path(args.html_out).expanduser().resolve()}")

        if args.json:
            print(json.dumps(json_payload, indent=2, ensure_ascii=False))
        else:
            print(
                f"Spin-Ice CMC [{res['preset_name']}] L={res['supercell']} (N={res['n_spins']}, "
                f"J1={res['J_global_K']:.3f} K, J2={res['J2_global_K']:.3f} K, "
                f"J3a={res['J3a_global_K']:.3f} K, J3b={res['J3b_global_K']:.3f} K, "
                f"D={res['D_dipolar_K']:.3f} K, N_d={res['demag_factor']})"
            )
            print(f"  Backend: {res['backend']}  |  elapsed = {res['elapsed_s']:.3f}s")
            print(
                f"  Low-T ({res['temperatures_K'][-1]:.3f} K): "
                f"E/N = {res['energy_per_spin_K'][-1]:+.5f} K, "
                f"C_v = {res['specific_heat_J_per_mol_K'][-1]:.4f} J/(mol K), "
                f"S/k_B = {res['low_T_residual_entropy_kB']:.4f} (Pauling {res['pauling_entropy_kB']:.4f}), "
                f"f_ice = {res['ice_rule_fraction'][-1]:.4f}, "
                f"chi_iso = {res['chi_iso_emu_per_mol_spin'][-1]:.4f} emu/mol-spin"
            )
            if "local_fields" in extras:
                lf_s = extras["local_fields"]
                print(
                    f"  Local field [{lf_s['site']}]: "
                    f"<|B|> = {lf_s['mean_field_magnitude_T']:.4f} +/- {lf_s['std_field_magnitude_T']:.4f} T"
                )
        return 0

    spec = _build_spec_from_args(args)

    if args.cmd == "compare-thermo":
        s_arg = str(args.solvers).strip()
        solvers_sel: Sequence[str] | None
        if not s_arg or s_arg.lower() == "auto":
            solvers_sel = None
        elif s_arg.lower() == "all":
            solvers_sel = ("all",)
        else:
            solvers_sel = [tok.strip() for tok in s_arg.split(",") if tok.strip()]
        rep_th = compare_finite_t_solvers(
            spec,
            args.temperatures,
            solvers=solvers_sel,
            chi_max=args.chi,
            ftlm_samples=args.ftlm_samples,
            metts_samples=args.metts_samples,
            compute_susceptibility=not args.no_susceptibility,
            energy_tol_meV=args.tol,
            seed=args.seed,
        )
        payload_th = rep_th.to_dict()
        _save_outputs(payload_th, args.json_out, None, quiet=args.json)
        if args.json:
            print(json.dumps(payload_th, indent=2, ensure_ascii=False))
        else:
            print(rep_th.format_table())
        return 0 if rep_th.all_consistent else 2

    if args.cmd == "compare-dynamics":
        eta_dyn = (
            float(args.broadening)
            if args.broadening is not None
            else (float(args.spectral_eta) if args.spectral_eta is not None else _DefaultFloat(0.28))
        )
        rep_dy = compare_dynamical_solvers(
            spec,
            args.temperatures,
            t_max_meV_inv=args.t_max,
            dt_meV_inv=args.dt,
            eta_broadening_meV=eta_dyn,
            chi_cool=args.chi_cool,
            chi_dyn=args.chi_dyn,
            nmr_isotope=args.isotope,
            hyperfine_T_per_muB=args.hyperfine,
            use_cpp=not args.no_cpp,
        )
        payload_dy = rep_dy.to_dict()
        _save_outputs(payload_dy, args.json_out, None, quiet=args.json)
        if args.json:
            print(json.dumps(payload_dy, indent=2, ensure_ascii=False))
        else:
            print(rep_dy.format_table())
        return 0 if rep_dy.passed else 2

    if args.cmd == "analyze":
        ana = analyze_model(spec)
        if args.json:
            print(json.dumps(ana, indent=2, ensure_ascii=False))
        else:
            hs = ana["hamiltonian_summary"]
            sy = ana["symmetries"]
            loc_d = hs.get("local_hilbert_dim", 2)
            print(f"Model: {spec.family}  |  P = {hs['num_spins']} sites/modes (dim = {loc_d}^{hs['num_spins']})  |  Pauli terms = {hs['num_pauli_terms']}  |  C++20 = {hs['cpp_backend_available']}")
            print(f"  Hamiltonian                 : {ana['hamiltonian_preview']}")
            print(f"  Plaquette flux [H, W_p] = 0 : {sy['plaquette_flux_conserved']}  (max ||[H, W_p]||_HS = {sy['max_flux_commutator_hs_norm']:.6f})")
            if sy["sample_flux_breaking_commutator_terms"]:
                print(f"  Flux-breaking terms (p=0)   : {', '.join(sy['sample_flux_breaking_commutator_terms'])}")
            print(f"  SU(2)/SO(3) spin conserved  : {sy['su2_spin_rotation_conserved']}  |  U(1) axes: {sy['u1_conserved_spin_axes']}")
            print(f"  Time-reversal Theta inv.    : {sy['time_reversal_invariant']}  |  Kramers doublets: {sy['kramers_degeneracy_guaranteed']}")
            if spec.is_spin1:
                print(
                    f"  Spin-1 SPT symmetries       : Z2xZ2_dihedral={sy.get('z2_dihedral_pi_rotation_spt_protected')}  |  "
                    f"AKLT_point={sy.get('aklt_integrable_point')}  |  sector dim={hs.get('canonical_sector_dim')}  |  "
                    f"MPO D_H={hs.get('mpo_max_bond_dim')}"
                )
            if spec.is_bosonic:
                ab = hs.get("analytical_bosonization") or {}
                print(
                    f"  Boson U(1)_N & Bosonization : d={loc_d} (n_max={hs.get('n_max')})  |  N_bosons={hs.get('n_bosons')} (n={hs.get('filling')})  |  "
                    f"sector dim={hs.get('canonical_sector_dim')}  |  MPO D_H={hs.get('mpo_max_bond_dim')}  |  K_LL(analytic)={ab.get('luttinger_K_analytic')}"
                )
            if spec.is_fermionic or spec.is_multilayer_hubbard:
                print(
                    f"  Fermion Z2^F / U(1)_N       : parity={sy.get('global_fermion_parity_conserved')}  |  "
                    f"U(1)_N={sy.get('u1_charge_conserved')}  |  sector dim={hs.get('canonical_sector_dim')}  |  "
                    f"hole_doping={hs.get('hole_doping')}"
                )
            if sy["klein_duality"]:
                kd = sy["klein_duality"]
                print(f"  4-sublattice Klein dual     : (J', K') = ({kd['J_dual']:+.4f}, {kd['K_dual']:+.4f}) [{kd['order_mapping']}]")
            print("  Eligible Solvers:")
            for sk, sv in ana["solver_eligibility"].items():
                mark = "OK " if sv["eligible"] else "NO "
                print(f"    [{mark}] {sk:13s}: {sv['reason']}")
            for w in ana["geometry_warnings"]:
                print(f"  [Geometry Note] {w}")
            for chk in ana.get("assumption_checklist", []):
                if not chk["explicitly_specified"]:
                    print(f"  [Defaulted Convention] {chk['parameter']}: {chk['resolved_value']}")
        return 0

    if args.cmd == "estimate":
        est = estimate_resources(spec, solver=args.solver, chi_max=args.chi, n_sweeps=args.sweeps)
        if args.json:
            print(json.dumps(est, indent=2, ensure_ascii=False))
        else:
            print(f"Estimate [{est['solver']}] (eligible={est['eligible']}, P={est['num_spins']}, cpp={est['cpp_accelerated']}):")
            print(f"  Memory : ~{est['estimated_memory_mib']} MiB   |   Wall time : ~{est['estimated_wall_time_s']} s")
            print(f"  Note   : {est['reason']}")
        return 0 if est["eligible"] else 2

    if args.cmd == "run":
        try:
            res = run_experiment(
                spec,
                solver=args.solver,
                temperature=args.temperature,
                temperatures=args.temperatures,
                chi_max=args.chi,
                n_sweeps=args.sweeps,
                n_trials=args.trials,
                compute_gap=not args.no_gap,
                compute_magic=args.magic,
                use_cpp=not args.no_cpp,
                seed=args.seed,
                allow_refusal_dict=False,
            )
        except SolverRefusalError as exc:
            if args.json:
                print(json.dumps(exc.structured, indent=2, ensure_ascii=False))
            else:
                print(f"[SOLVER GUARDRAIL REFUSAL] Requested solver {exc.structured['requested_solver']!r} refused:", file=sys.stderr)
                print(f"  Reason      : {exc.structured['reason']}", file=sys.stderr)
                print(f"  Alternatives: {', '.join(exc.structured['recommended_alternatives'])}", file=sys.stderr)
            return 2

        _save_outputs(res, args.json_out, args.html_out, quiet=args.json)
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            ob = res["observables"]
            cert = res["certificate"]
            print(f"Completed [{res['solver']}] via {cert['backend_used']} on {spec.family} (P = {spec._remaining_modes()}):")
            if "energy_per_spin" in ob and isinstance(ob["energy_per_spin"], (int, float)):
                print(f"  E / P           = {ob['energy_per_spin']:+.8f}   (Var/P^2 = {cert['energy_variance_per_spin2']})")
            if ob.get("energy_per_site") is not None:
                print(f"  E / site        = {ob['energy_per_site']:+.8f}")
            if ob.get("fermion_parity") is not None:
                print(
                    f"  Parity <(-1)^N> = {ob['fermion_parity']:+.8f}   "
                    f"(Var(N) = {ob.get('particle_number_variance', 0.0):.2e}, <N> = {ob.get('n_elec_expectation', 0.0):.4f})"
                )
            for pk in (
                "pair_rung_singlet_conn_nonlocal_sum",
                "pair_rung_leg_cross_conn_sum",
                "pair_leg_singlet_conn_nonlocal_sum",
                "pair_swave_conn_nonlocal_sum",
                "pair_bond_singlet_conn_nonlocal_sum",
                "pair_triplet_pwave_conn_nonlocal_sum",
                "pair_interlayer_nonlocal_sum",
                "pair_interlayer_nonlocal_nn_mean",
                "pair_interband_BA_conn",
                "pair_intralayer_parallel_disjoint_mean",
                "pair_intralayer_perp_disjoint_mean",
            ):
                if pk == "pair_bond_singlet_conn_nonlocal_sum" and ob.get("pair_rung_singlet_conn_nonlocal_sum") is not None:
                    continue
                if ob.get(pk) is not None:
                    print(f"  {pk:35s} = {ob[pk]:+.6f}")
            if ob.get("d_wave_sign_reversal_verified") is not None:
                print(f"  d-wave sign rev.= {ob['d_wave_sign_reversal_verified']}")
            if ob.get("intralayer_d_wave_sign_reversal_verified") is not None:
                print(
                    f"  Multilayer pair = intralayer_d_wave={ob['intralayer_d_wave_sign_reversal_verified']}  |  "
                    f"interlayer_s_pm={ob.get('s_pm_sign_reversal_verified')}  |  layers=<n>={ob.get('layer_occupancies')}"
                )
            if ob.get("dominant_pairing_candidate"):
                print(f"  Dominant channel= {ob['dominant_pairing_candidate']}")
            if ob.get("spin_gap") is not None:
                print(f"  Triplet spin gap= {ob['spin_gap']:.6f}")
            if ob.get("string_order_bulk") is not None:
                print(f"  String order O_z= {ob['string_order_bulk']:+.6f}   (staggered <SzSz> = {ob.get('staggered_zz_bulk', 0.0):+.6f})")
            if ob.get("haldane_gap") is not None:
                print(f"  Haldane gap     = {ob['haldane_gap']:.6f}")
            if ob.get("edge_triplet_splitting") is not None:
                print(f"  Edge splitting  = {ob['edge_triplet_splitting']:.6e}")
            if ob.get("spt_entanglement_doublet_splitting") is not None:
                print(f"  SPT |p_0 - p_1| = {ob['spt_entanglement_doublet_splitting']:.6e}")
            if ob.get("condensate_fraction") is not None:
                print(
                    f"  Quasi-BEC f_cond= {ob['condensate_fraction']:.6f}   "
                    f"(n(k=0)/N = {ob.get('n_k0_fraction', 0.0):.6f}, Var(n_i) = {ob.get('onsite_number_variance', 0.0):.6f}, "
                    f"max P(n_max) = {ob.get('max_cutoff_occupancy_prob', 0.0):.4e})"
                )
            if ob.get("luttinger_K_est") is not None:
                k_a = ob.get("luttinger_K_analytic")
                ka_str = f"   (analytic K_LL = {k_a:.6f})" if k_a is not None else ""
                print(f"  Luttinger K_LL  = {ob['luttinger_K_est']:.6f}{ka_str}")
            if ob.get("mott_charge_gap") is not None:
                print(f"  Mott charge gap = {ob['mott_charge_gap']:.6f}")
            if ob.get("impurity_s2") is not None:
                print(
                    f"  Impurity <S_f^2>= {ob['impurity_s2']:.6f}   "
                    f"(sum <S_f.s_r> = {ob.get('impurity_bath_singlet_sum', 0.0):+.6f}, "
                    f"S_imp = {ob.get('impurity_entanglement_entropy', 0.0):.5f}, "
                    f"<n_f> = {ob.get('impurity_occupancy', 0.0):.5f})"
                )
            if ob.get("kondo_peak_A0") is not None:
                print(
                    f"  Spectral A_f(0) = {ob['kondo_peak_A0']:.6f}   "
                    f"(int A(w)dw = {ob.get('spectral_weight_sum', 0.0):.8f}, "
                    f"|d_mu1| = {ob.get('spectral_first_moment_error', 0.0):.2e}, "
                    f"w_Hubbard+ = {ob.get('hubbard_satellite_omega_pos')})"
                )
            for note in spec._unused_input_notes:
                print(f"  WARNING         = {note}")
            if cert.get("fock_cutoff_warning"):
                print(f"  WARNING         = {cert['fock_cutoff_warning']}")
            if ob.get("ground_state_warning"):
                print(f"  WARNING         = {ob['ground_state_warning']}")
            if ob.get("free_majorana_caveat"):
                print(f"  Caveat          = {ob['free_majorana_caveat']}")
            if ob.get("regime_diagnosis"):
                print(f"  Impurity regime = {ob['regime_diagnosis']}")
            if ob.get("phase_diagnosis"):
                if ob.get("ground_state_missed"):
                    print(f"  Phase diagnosis = {ob['phase_diagnosis']} (within fixed S^z sector; not global ground state)")
                else:
                    print(f"  Phase diagnosis = {ob['phase_diagnosis']}")
            if ob.get("gap") is not None and ob.get("haldane_gap") is None and ob.get("mott_charge_gap") is None:
                print(f"  Excitation gap  = {ob['gap']:.6f}")
            if ob.get("mean_flux") is not None and isinstance(ob["mean_flux"], (int, float)):
                print(f"  Mean flux <W_p> = {ob['mean_flux']:+.6f}   (||[H,W_p]||_HS = {cert['max_flux_commutator_hs_norm']:.5f})")
            for ok in ("m_neel_bragg", "m_zigzag_bragg", "m_stripy_bragg", "m_fm_bragg"):
                if ob.get(ok) is not None:
                    print(f"  {ok:15s} = {ob[ok]:.6f}")
            if ob.get("magic_m2") is not None:
                print(f"  Magic M_2 / P   = {float(ob['magic_m2']) / spec._remaining_modes():.6f}")
            if cert["cross_checks"]:
                print(f"  Cross-checks    = {cert['cross_checks']}")
        return 0

    if args.cmd == "compare":
        s_list = [s.strip() for s in args.solvers.split(",") if s.strip()]
        res = compare_solvers(
            spec,
            solvers=s_list,
            chi_max=args.chi,
            n_sweeps=args.sweeps,
            n_trials=args.trials,
            compute_gap=args.gap,
            compute_magic=args.magic,
            use_cpp=not args.no_cpp,
            seed=args.seed,
        )
        _save_outputs(res, args.json_out, args.html_out, quiet=args.json)
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            cmp = res["comparison"]
            print(f"Solver Comparison on {spec.family} (P = {spec._remaining_modes()}, chi = {args.chi}):")
            for sk, sv in cmp["per_solver"].items():
                if not sv.get("eligible"):
                    print(f"  - {sk:10s}: REFUSED ({sv.get('reason')})")
                else:
                    err_s = f"{sv['abs_energy_error_per_spin']:.2e}" if sv["abs_energy_error_per_spin"] is not None else "ref"
                    print(
                        f"  - {sk:10s}: E/P = {sv['energy_per_spin']:+.8f} | |dE|/P = {err_s:>8s} | "
                        f"Var = {sv.get('energy_variance') or 0.0:.2e} | S_EE = {sv.get('half_cut_entropy') or 0.0:.4f} | "
                        f"t = {sv.get('elapsed_s') or 0.0:.3f}s"
                    )
            for note in spec._unused_input_notes:
                print(f"  WARNING: {note}")
            _print_ground_state_warnings((sk, r.get("observables")) for sk, r in res["runs"].items())
            if "camps_entanglement_reduction_pct" in cmp:
                print(f"  CAMPS vs MPS S_EE reduction : {cmp['camps_entanglement_reduction_pct']}%")
        return 0

    if args.cmd == "scan":
        s_list = [s.strip() for s in args.solvers.split(",") if s.strip()]
        res = scan_parameter(
            spec,
            args.param,
            args.values,
            solvers=s_list,
            chi_max=args.chi,
            n_sweeps=args.sweeps,
            n_trials=args.trials,
            compute_gap=not args.no_gap,
            compute_magic=args.magic,
            use_cpp=not args.no_cpp,
            seed=args.seed,
        )
        _save_outputs(res, args.json_out, args.html_out, quiet=args.json)
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            print(f"1D Parameter Scan [{spec.family}, P={spec._remaining_modes()}] sweeping {args.param} ({len(args.values)} points, {res['wall_time_s']}s):")
            for note in spec._unused_input_notes:
                print(f"  WARNING: {note}")
            _print_ground_state_warnings(
                (
                    f"{args.param} = {pt['param_value']:+.4f}"
                    if len(s_list) == 1
                    else f"{args.param} = {pt['param_value']:+.4f} ({sk})",
                    pt["runs"][sk].get("observables"),
                )
                for pt in res["points"]
                for sk in s_list
            )
            for pt, sk in ((pt, sk) for pt in res["points"] for sk in s_list):
                r0 = pt["runs"][sk]
                lead = f"{args.param} = {pt['param_value']:+7.4f}" + ("" if len(s_list) == 1 else f" | {sk}")
                if not r0.get("eligible"):
                    print(f"  {args.param} = {pt['param_value']:+7.4f} | {sk} REFUSED ({r0.get('reason')})")
                    continue
                ob = r0.get("observables", {})
                e_str = f"{ob['energy_per_spin']:+.6f}" if "energy_per_spin" in ob else "N/A"
                w_str = f"{ob['mean_flux']:+.4f}" if isinstance(ob.get("mean_flux"), (int, float)) else "N/A"
                g_str = f"{ob['gap']:.4f}" if isinstance(ob.get("gap"), (int, float)) else "N/A"
                if spec.is_multilayer_hubbard:
                    pp = ob.get("pair_interlayer_nonlocal_nn_mean")
                    pba = ob.get("pair_interband_BA_conn")
                    pxy = ob.get("pair_intralayer_perp_disjoint_mean")
                    print(
                        f"  {lead} | E/site = {ob.get('energy_per_site', 0.0):+.6f} | "
                        f"P_perp(1) = {pp if pp is not None else 0.0:+.5f} | P_BA = {pba if pba is not None else 0.0:+.5f} | "
                        f"P_intra_xy = {pxy if pxy is not None else 0.0:+.5f} | dom = {ob.get('dominant_pairing_candidate', 'N/A')}"
                    )
                elif spec.is_fermionic:
                    if spec.family == "hubbard_2d":
                        pr_c = ob.get("pair_rung_singlet_conn_nonlocal_sum")
                        prl_c = ob.get("pair_rung_leg_cross_conn_sum")
                        sg_s = f"{ob['spin_gap']:.4f}" if isinstance(ob.get("spin_gap"), (int, float)) else "N/A"
                        print(
                            f"  {lead} | E/site = {ob.get('energy_per_site', 0.0):+.6f} | "
                            f"P_rung = {pr_c if pr_c is not None else 0.0:+.5f} | P_rl = {prl_c if prl_c is not None else 0.0:+.5f} | "
                            f"spin_gap = {sg_s} | dom = {ob.get('dominant_pairing_candidate', 'N/A')}"
                        )
                    else:
                        p_conn = ob.get("pair_swave_conn_nonlocal_sum", ob.get("pair_triplet_pwave_conn_nonlocal_sum"))
                        p_str = f"{p_conn:+.5f}" if isinstance(p_conn, (int, float)) else "N/A"
                        print(
                            f"  {lead} | E/site = {ob.get('energy_per_site', 0.0):+.6f} | "
                            f"Sigma_r>=1 P_conn = {p_str} | gap = {g_str} | dom = {ob.get('dominant_pairing_candidate', 'N/A')}"
                        )
                elif spec.is_spin1:
                    oz = ob.get("string_order_bulk", 0.0)
                    szb = ob.get("staggered_zz_bulk", 0.0)
                    ds = ob.get("spt_entanglement_doublet_splitting", 0.0)
                    print(
                        f"  {lead} | E/L = {e_str} | "
                        f"O_str^z = {oz:+.5f} | (-1)^r<SzSz> = {szb:+.5f} | |p0-p1| = {ds:.4f} | gap = {g_str} | {ob.get('phase_diagnosis', '')}"
                    )
                elif spec.is_bosonic:
                    fc = ob.get("condensate_fraction", 0.0)
                    kl = ob.get("luttinger_K_est", 0.0)
                    vn = ob.get("onsite_number_variance", 0.0)
                    print(
                        f"  {lead} | E/L = {e_str} | "
                        f"f_cond = {fc:.5f} | K_LL = {kl:.5f} | Var(n) = {vn:.5f} | gap = {g_str} | {ob.get('phase_diagnosis', '')}"
                    )
                else:
                    print(
                        f"  {lead} | ||[H,W_p]|| = {pt['max_flux_commutator_hs_norm']:.4f} | "
                        f"E/P = {e_str} | <W_p> = {w_str} | gap = {g_str}"
                    )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
