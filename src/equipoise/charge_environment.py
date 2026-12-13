# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Charged-defect environment of a diamond NV^- center: where the ionized donors (N_s^+) sit and the
electric field they (and the other negatively charged acceptors) produce at the NV.

When an NV captures an electron (NV^0 -> NV^-), some substitutional nitrogen gives it up
(N_s^0 = P1 -> N_s^+, nonmagnetic). Which nitrogen does so decides

* how many P1 spins remain close to the NV (the donor that gave the electron is often the nearest
  nitrogen, so the nearest shells are depleted of P1), and
* the local electric field at the NV (an N_s^+ at 2 nm gives ~6e5 V/cm in diamond), which splits and
  shifts the NV ground-state levels through its Stark coupling.

Placement models (`ChargeEnvironment.model`)
-------------------------------------------
* `"uncorrelated"`: N_s^+ and the background acceptors (charge -1) at random sites, independent of the
  NV and of each other (the neutral P1 bath is independent too).
* `"nearest_donor"`: every acceptor (the NV itself and the background acceptors) takes the electron of
  its nearest still-neutral nitrogen, shortest pairs first (iterated removal of mutually nearest
  acceptor-donor pairs, i.e. greedy matching). A tunnelling-limited, low-temperature picture.
* `"coulomb_equilibrium"`: the ionized donors are redistributed among the nitrogen sites near the NV
  by Metropolis Monte Carlo with the screened Coulomb energy of all charges, at the freeze-out
  temperature `freeze_out_temperature_K` (electrons stop hopping when the sample cools after the
  NV-forming anneal). Starts from `"nearest_donor"`; charges outside the anneal region stay fixed.

Charges are point charges screened by the static dielectric constant of diamond (5.7); the NV^-
charge sits at the vacancy site.

NV^- ground-state Stark coupling (NV frame: z || NV axis, x in a {110} mirror plane)
---------------------------------------------------------------------------------
$$
H_E / h = d_\parallel E_z \left(S_z^2 - \tfrac{2}{3}\right)
          - d_\perp \left[E_x \left(S_x^2 - S_y^2\right) - E_y \left(S_x S_y + S_y S_x\right)\right],
$$
the C3v-invariant form (the pair `(S_x^2 - S_y^2, -(S_x S_y + S_y S_x))` transforms like `(E_x, E_y)`).
`d_parallel = 0.35 Hz cm/V`, `d_perp = 17 Hz cm/V` (van Oort & Glasbeek 1990). The overall sign of
the transverse term is a convention; at B = 0 a transverse field splits m_S = +-1 by `2 d_perp |E_perp|`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np

from .resonance import ParameterProvenance

__all__ = [
    "COULOMB_EV_NM",
    "DIAMOND_RELATIVE_PERMITTIVITY",
    "NV_STARK_PARAMETERS",
    "ChargeEnvironment",
    "nv_stark_hamiltonian_MHz",
    "electric_field_V_per_cm",
    "sample_charge_configuration",
    "charge_environment_from_neutrality",
]

COULOMB_EV_NM: float = 1.439964547  # e^2 / (4 pi eps0) in eV nm
DIAMOND_RELATIVE_PERMITTIVITY: float = 5.7

_STARK_REF = "van Oort & Glasbeek, Chem. Phys. Lett. 168, 529 (1990); Doherty et al., Phys. Rev. B 85, 205203 (2012)"
NV_STARK_PARAMETERS: Dict[str, Tuple[float, ParameterProvenance]] = {
    "d_parallel_Hz_cm_per_V": (
        0.35,
        ParameterProvenance(source="literature", convention="NV^- ground state, axial Stark: d_par E_z (S_z^2 - 2/3)",
                            reference=_STARK_REF, unit="Hz cm/V"),
    ),
    "d_perp_Hz_cm_per_V": (
        17.0,
        ParameterProvenance(source="literature",
                            convention="NV^- ground state, transverse Stark: splitting 2 d_perp |E_perp| at B = 0",
                            reference=_STARK_REF, unit="Hz cm/V"),
    ),
    "relative_permittivity": (
        DIAMOND_RELATIVE_PERMITTIVITY,
        ParameterProvenance(source="literature", convention="static dielectric constant of diamond", unit="dimensionless",
                            notes="point charges, no local-field correction"),
    ),
}

_MODELS = ("uncorrelated", "nearest_donor", "coulomb_equilibrium")


@dataclass(frozen=True)
class ChargeEnvironment:
    """
    Charged defects around the NV^-.

    `acceptor_ppm`: density of negatively charged acceptors other than the central NV (each -1; e.g.
    the other NV^- centers and vacancy complexes). By neutrality the ionized-donor (N_s^+) density
    equals it. The neutral P1 density is given separately (`concentration_ppm` of the bath).
    """

    acceptor_ppm: float
    model: str = "nearest_donor"
    freeze_out_temperature_K: float | None = None
    relative_permittivity: float = DIAMOND_RELATIVE_PERMITTIVITY
    anneal_radius_factor: float = 4.0
    anneal_sweeps: int = 30
    charge_radius_factor: float = 6.0
    d_parallel_Hz_cm_per_V: float = NV_STARK_PARAMETERS["d_parallel_Hz_cm_per_V"][0]
    d_perp_Hz_cm_per_V: float = NV_STARK_PARAMETERS["d_perp_Hz_cm_per_V"][0]

    def __post_init__(self):
        if float(self.acceptor_ppm) < 0.0:
            raise ValueError("acceptor_ppm must be >= 0.")
        if self.model not in _MODELS:
            raise ValueError(f"Unknown charge model {self.model!r}; expected one of {_MODELS}.")
        if self.model == "coulomb_equilibrium" and (
            self.freeze_out_temperature_K is None or float(self.freeze_out_temperature_K) <= 0.0
        ):
            raise ValueError("model='coulomb_equilibrium' needs a positive freeze_out_temperature_K.")
        if float(self.relative_permittivity) <= 0.0:
            raise ValueError("relative_permittivity must be > 0.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def nv_stark_hamiltonian_MHz(
    e_field_nv_V_per_cm: Sequence[float],
    s_ops: Sequence[np.ndarray],
    *,
    d_parallel_Hz_cm_per_V: float = NV_STARK_PARAMETERS["d_parallel_Hz_cm_per_V"][0],
    d_perp_Hz_cm_per_V: float = NV_STARK_PARAMETERS["d_perp_Hz_cm_per_V"][0],
) -> np.ndarray:
    """NV^- ground-state Stark Hamiltonian (MHz) for a field in the NV frame (V/cm); `s_ops` = (S_x, S_y, S_z)."""
    ex, ey, ez = (float(x) for x in np.asarray(e_field_nv_V_per_cm, dtype=np.float64).reshape(3))
    sx, sy, sz = (np.asarray(o) for o in s_ops)
    eye = np.eye(sz.shape[0])
    dpar = float(d_parallel_Hz_cm_per_V) * 1.0e-6
    dperp = float(d_perp_Hz_cm_per_V) * 1.0e-6
    return dpar * ez * (sz @ sz - (2.0 / 3.0) * eye) - dperp * (
        ex * (sx @ sx - sy @ sy) - ey * (sx @ sy + sy @ sx)
    )


def electric_field_V_per_cm(
    positions_nm: np.ndarray,
    charges: np.ndarray,
    *,
    at_nm: Sequence[float] = (0.0, 0.0, 0.0),
    relative_permittivity: float = DIAMOND_RELATIVE_PERMITTIVITY,
) -> np.ndarray:
    """Screened Coulomb field (V/cm) at `at_nm` from point charges (units of e); charges at `at_nm` are skipped."""
    r = np.asarray(positions_nm, dtype=np.float64).reshape(-1, 3) - np.asarray(at_nm, dtype=np.float64)[None, :]
    q = np.asarray(charges, dtype=np.float64).reshape(-1)
    d = np.linalg.norm(r, axis=1)
    ok = d > 1.0e-9
    if not np.any(ok):
        return np.zeros(3)
    # field at the origin from charge q at r points along -r for q > 0
    e_v_per_nm = -COULOMB_EV_NM / float(relative_permittivity) * np.sum(
        (q[ok] / d[ok] ** 3)[:, None] * r[ok], axis=0
    )
    return e_v_per_nm * 1.0e7


# ----------------------------------------------------------------------------------------------
# Placement
# ----------------------------------------------------------------------------------------------


def _greedy_pairs(acc: np.ndarray, don: np.ndarray) -> np.ndarray:
    """Index of the donor ionized by each acceptor (-1: none left), shortest pairs first."""
    na, nd = acc.shape[0], don.shape[0]
    out = -np.ones(na, dtype=np.int64)
    if na == 0 or nd == 0:
        return out
    dist = np.linalg.norm(acc[:, None, :] - don[None, :, :], axis=2)
    free_a = np.ones(na, dtype=bool)
    free_d = np.ones(nd, dtype=bool)
    big = np.inf
    while np.any(free_a) and np.any(free_d):
        dm = np.where(free_a[:, None] & free_d[None, :], dist, big)
        best_d = np.argmin(dm, axis=1)
        best_a = np.argmin(dm, axis=0)
        ia = np.nonzero(free_a)[0]
        mutual = ia[(best_a[best_d[ia]] == ia) & np.isfinite(dm[ia, best_d[ia]])]
        if mutual.size == 0:
            break
        out[mutual] = best_d[mutual]
        free_a[mutual] = False
        free_d[best_d[mutual]] = False
    return out


def _coulomb_anneal(
    don: np.ndarray,
    ionized: np.ndarray,
    acc: np.ndarray,
    rng: np.random.Generator,
    *,
    anneal_radius_nm: float,
    temperature_K: float,
    sweeps: int,
    eps_r: float,
) -> Tuple[np.ndarray, float]:
    """Metropolis redistribution of the + charges among donors within `anneal_radius_nm` of the origin."""
    k_e = COULOMB_EV_NM / eps_r
    kt = 8.617333262e-5 * float(temperature_K)
    region = np.nonzero(np.linalg.norm(don, axis=1) <= anneal_radius_nm)[0]
    if region.size < 2:
        return ionized, 0.0
    ion = ionized.copy()
    reg_pos = don[region]
    # fixed charges: all acceptors (-1) and ionized donors outside the region (+1)
    outside_ion = np.setdiff1d(np.nonzero(ion)[0], region, assume_unique=False)
    fix_pos = np.vstack([acc, don[outside_ion]]) if outside_ion.size else acc
    fix_q = np.concatenate([-np.ones(acc.shape[0]), np.ones(outside_ion.size)])
    d_fix = np.linalg.norm(reg_pos[:, None, :] - fix_pos[None, :, :], axis=2)
    phi_out = np.sum(fix_q[None, :] / np.maximum(d_fix, 1.0e-9), axis=1)
    d_in = np.linalg.norm(reg_pos[:, None, :] - reg_pos[None, :, :], axis=2)
    inv = np.zeros_like(d_in)
    nz = d_in > 1.0e-9
    inv[nz] = 1.0 / d_in[nz]
    occ = ion[region].astype(np.float64)
    phi = phi_out + inv @ occ  # potential (units e/nm, unscreened factor k_e applied below) at each region donor
    n_plus = int(np.sum(occ))
    n_free = region.size - n_plus
    if n_plus == 0 or n_free == 0:
        return ion, 0.0
    de_total = 0.0
    for _ in range(int(sweeps) * n_plus):
        plus = np.nonzero(occ > 0.5)[0]
        free = np.nonzero(occ < 0.5)[0]
        i = int(plus[rng.integers(plus.size)])
        j = int(free[rng.integers(free.size)])
        de = k_e * (phi[j] - inv[i, j] - phi[i])
        if de <= 0.0 or rng.random() < math.exp(-de / kt):
            occ[i] = 0.0
            occ[j] = 1.0
            phi += inv[:, j] - inv[:, i]
            de_total += de
    ion[region] = occ > 0.5
    return ion, de_total


def sample_charge_configuration(
    p1_ppm: float,
    environment: ChargeEnvironment,
    rng: np.random.Generator,
    *,
    radius_nm: float,
    min_distance_nm: float = 0.0,
    deformation: np.ndarray | None = None,
) -> Dict[str, Any]:
    """
    One configuration of neutral P1, N_s^+ and background acceptors (crystal frame, nm, NV vacancy at
    the origin) inside `radius_nm`, and the electric field at the NV (crystal frame, V/cm).

    For the correlated models all nitrogen is drawn at density `p1_ppm + acceptor_ppm` and one donor
    per acceptor (the NV included) is ionized, so the neutral P1 density far from the NV is `p1_ppm`.
    The charges are placed within `charge_radius_factor` mean nitrogen spacings
    `r_s = (3 / 4 pi n_N)^{1/3}` of the NV (acceptor-donor pairs farther out are nearly neutral
    dipoles); beyond that radius the P1 bath is uniform at `p1_ppm`. `deformation` (`F`, crystal frame)
    maps the lattice positions to the stressed crystal before the field is computed.
    """
    from .p1_bath import (  # local import: p1_bath imports this module
        DIAMOND_LATTICE_CONSTANT_NM,
        _NV_NITROGEN_SITE,
        _NV_VACANCY_SITE,
        _nearest_diamond_site_nm,
        sample_p1_sites_nm,
    )

    env = environment
    acc_ppm = float(env.acceptor_ppm)
    n_exc = 0
    if acc_ppm > 0.0:
        acc, _ = sample_p1_sites_nm(acc_ppm, rng, radius_nm=radius_nm, min_distance_nm=0.0)
    else:
        acc = np.zeros((0, 3))
    if env.model == "uncorrelated":
        p1, n_exc = sample_p1_sites_nm(p1_ppm, rng, radius_nm=radius_nm, min_distance_nm=min_distance_nm)
        plus, _ = (sample_p1_sites_nm(acc_ppm, rng, radius_nm=radius_nm, min_distance_nm=min_distance_nm)
                   if acc_ppm > 0.0 else (np.zeros((0, 3)), 0))
        # the NV's own donor: consume the exact same (rng.normal(3), rng.random()) stream, snapped to a valid diamond site
        r_hi = float(radius_nm)
        r_lo = min(max(0.0, float(min_distance_nm)), 0.9 * r_hi)
        r_samp = r_hi + 0.5 * DIAMOND_LATTICE_CONSTANT_NM
        taken = np.vstack([p1, plus]) if (p1.shape[0] + plus.shape[0]) > 0 else np.zeros((0, 3))
        u0 = rng.normal(size=3)
        w0 = float(rng.random())
        u0_nrm = float(np.linalg.norm(u0))
        extra = None
        if u0_nrm > 1.0e-15:
            pt0 = (u0 / u0_nrm) * ((r_lo**3 + (r_hi**3 - r_lo**3) * w0) ** (1.0 / 3.0))
            cand0 = _nearest_diamond_site_nm(pt0[None, :])
            d0 = float(np.linalg.norm(cand0[0]))
            own0 = bool(
                np.all(np.abs(cand0[0] - _NV_VACANCY_SITE) < 1e-6)
                or np.all(np.abs(cand0[0] - _NV_NITROGEN_SITE) < 1e-6)
            )
            dup0 = bool(taken.shape[0] > 0 and np.any(np.all(np.abs(taken - cand0[0]) < 1e-6, axis=1)))
            if (not own0) and (not dup0) and (d0 >= float(min_distance_nm)) and (d0 <= r_hi):
                extra = cand0[0]
        if extra is None:
            seed_words = np.frombuffer(np.array([u0[0], u0[1], u0[2], w0], dtype=np.float64).tobytes(), dtype=np.uint32)
            sub_rng = np.random.default_rng(seed_words)
            for _ in range(8):
                u = sub_rng.normal(size=(32, 3))
                u /= np.linalg.norm(u, axis=1)[:, None]
                rad = (r_lo**3 + (r_samp**3 - r_lo**3) * sub_rng.random(32)) ** (1.0 / 3.0)
                cand = _nearest_diamond_site_nm(u * rad[:, None])
                own = np.all(np.abs(cand - _NV_VACANCY_SITE) < 1e-6, axis=1) | np.all(
                    np.abs(cand - _NV_NITROGEN_SITE) < 1e-6, axis=1
                )
                dist = np.linalg.norm(cand, axis=1)
                ok = (~own) & (dist >= float(min_distance_nm)) & (dist <= r_hi)
                if taken.shape[0] > 0 and np.any(ok):
                    dup = np.any(np.all(np.abs(cand[:, None, :] - taken[None, :, :]) < 1e-6, axis=2), axis=1)
                    ok &= ~dup
                if np.any(ok):
                    extra = cand[int(np.nonzero(ok)[0][0])]
                    break
            if extra is None:
                u1 = sub_rng.normal(size=3)
                extra = u1 / np.linalg.norm(u1) * ((r_lo**3 + (r_hi**3 - r_lo**3) * sub_rng.random()) ** (1.0 / 3.0))
        plus = np.vstack([plus, extra[None, :]])
        energy_change = 0.0
    else:
        n_tot = (p1_ppm + acc_ppm) * 1.0e-6 * (8.0 / 0.356683**3)
        r_s = (3.0 / (4.0 * math.pi * n_tot)) ** (1.0 / 3.0) if n_tot > 0.0 else float("inf")
        r_c = min(float(radius_nm), float(env.charge_radius_factor) * r_s)
        acc = acc[np.linalg.norm(acc, axis=1) <= r_c] if acc.shape[0] else acc
        don, n_exc = sample_p1_sites_nm(p1_ppm + acc_ppm, rng, radius_nm=r_c, min_distance_nm=min_distance_nm)
        if r_c < float(radius_nm):
            outer, _ = sample_p1_sites_nm(p1_ppm, rng, radius_nm=radius_nm, min_distance_nm=min_distance_nm)
            outer = outer[np.linalg.norm(outer, axis=1) > r_c]
        else:
            outer = np.zeros((0, 3))
        all_acc = np.vstack([np.zeros((1, 3)), acc])
        pair = _greedy_pairs(all_acc, don)
        ion = np.zeros(don.shape[0], dtype=bool)
        ion[pair[pair >= 0]] = True
        energy_change = 0.0
        if env.model == "coulomb_equilibrium" and don.shape[0] > 0:
            ion, energy_change = _coulomb_anneal(
                don, ion, all_acc, rng,
                anneal_radius_nm=min(r_c, float(env.anneal_radius_factor) * r_s),
                temperature_K=float(env.freeze_out_temperature_K), sweeps=int(env.anneal_sweeps),
                eps_r=float(env.relative_permittivity),
            )
        p1 = np.vstack([don[~ion], outer])
        plus = don[ion]
    if deformation is not None:  # lattice positions -> deformed (stressed) positions, r -> F r
        f_t = np.asarray(deformation, dtype=np.float64).reshape(3, 3).T
        p1, plus, acc = p1 @ f_t, plus @ f_t, acc @ f_t
    pos = np.vstack([plus, acc]) if acc.shape[0] else plus
    q = np.concatenate([np.ones(plus.shape[0]), -np.ones(acc.shape[0])])
    field = electric_field_V_per_cm(pos, q, relative_permittivity=float(env.relative_permittivity))
    d_plus = np.linalg.norm(plus, axis=1)
    return {
        "p1_sites_nm": p1,
        "ionized_donor_sites_nm": plus,
        "acceptor_sites_nm": acc,
        "electric_field_V_per_cm": field,
        "nearest_ionized_donor_nm": float(np.min(d_plus)) if d_plus.size else float("inf"),
        "n_excluded": int(n_exc),
        "anneal_energy_change_eV": float(energy_change),
    }


def charge_environment_from_neutrality(
    solution: Mapping[str, Any],
    *,
    donor: str = "N_s",
    host_atoms_per_cm3: float | None = None,
    **environment_kwargs: Any,
) -> Tuple[float, ChargeEnvironment]:
    """
    `(p1_ppm, ChargeEnvironment)` from `solve_charge_neutrality`: the neutral donor density is the P1
    bath; the ionized-donor density (= compensating acceptor charge) sets `acceptor_ppm`.
    """
    from .charge_neutrality import cm3_to_ppm

    conc = solution["charge_concentrations_cm3"][donor]
    kw = {} if host_atoms_per_cm3 is None else {"host_atoms_per_cm3": float(host_atoms_per_cm3)}
    p1_ppm = cm3_to_ppm(float(conc.get(0, 0.0)), **kw)
    plus_ppm = cm3_to_ppm(float(sum(q * c for q, c in conc.items() if q > 0)), **kw)
    return p1_ppm, ChargeEnvironment(acceptor_ppm=plus_ppm, **environment_kwargs)
