# Design note: a magnon-BEC state consistent with the Matsumoto *et al.* (2024) transition

Status: proposal, not implemented. No engine behaviour changes with this note.

## Problem

`Quasi2DMagnonBECModel` has two transition temperatures:

- `critical_temperature_K(h)`: the boundary of the state returned by `point_state(T, h)` (Hartree-Fock-Popov with
  2D BKT quasi-condensate infrared screening since 0.9.2; `critical_temperature_hfp_K` without the screening);
- `quasi2d_bec_temperature_matsumoto_K(h)`: Eqs. (2)-(3) of Y. Matsumoto *et al.*, *Nat. Phys.* **20**, 1131 (2024),
  `<n_c> = D k_B T [ln(k_B T / E_c) + 2]` with `g mu_B (H_s - H) = 2 U_eff(<n_c>) <n_c>`, which follows the measured
  `C/T` and `dM/dT` anomalies of YbCl3 near `H_s` with the preset `J_perp / J`.

`point_state` has no way to put its condensate onset at the second one. A downstream response calculation that needs
`n_0(T, h)`, `n_th(T, h)` and `mu` with the transition at the Matsumoto `T_c` currently evaluates the mean-field state
at a rescaled temperature, `point_state(T * s(h), h)` with `s(h) = T_c^{MF}(h) / T_c^{Matsumoto}(h)`. For the YbCl3
preset (`J_perp / J = 2e-5`, equipoise 07a9a71) `s = 1.85` at 0 T, 1.22 at 5 T and 1.00 at 5.8 T. The rescaling
places the transition correctly but distorts everything else that depends on `T` (thermal magnon density, Bogoliubov
stiffness, entropy), and has to be stated as a factor wherever the results are shown.

## Proposal

A new default-valued keyword, `point_state(T, h, *, tc_model="screened")`, with `"matsumoto"` solving the state from
the same ingredients as the Matsumoto relation:

1. Normal phase (`T > T_c^{Matsumoto}(h)`): unchanged density equation, but with the Matsumoto density of states
   (`D sqrt(E / E_c)` below `E_c = 2 J_perp`, `D` above) and `U_eff(n) = -U_0 [1/ln n + 1/ln(J_perp / J)]`, so that the
   gap closes exactly at `T_c^{Matsumoto}`.
2. Condensed phase: thermal (non-condensed) density pinned at its critical value `n_c(T)` from the same integral,
   total density from `g mu_B (H_s - H) = 2 U_eff(n) n`, condensate `n_0 = n - n_c(T)` (Popov form), which vanishes
   continuously at `T_c^{Matsumoto}`.
3. A grand potential `Omega(mu, T)` with `n = -d Omega / d mu` for this construction, so that `M`, `dM/dH`, `S` and
   `C` stay Maxwell-consistent (the current engine checks this to `< 4e-12`); without it the density equations alone
   are not enough for the thermodynamic outputs.

## Checks it would need

- `n_0 -> 0` at `quasi2d_bec_temperature_matsumoto_K(h)` for all `h < H_s` and all preset `J_perp / J`.
- Maxwell relations `dS/dH = dM/dT` and `S(T) = int C/T dT` to the same tolerance as the current state.
- Reduction to the current state when the Matsumoto ingredients are replaced by the engine's (same DoS and `U_eff`).
- `tc_model="screened"` (default) bit-identical to the current `point_state`.

## Until then

Downstream code that rescales temperature should record `s(h)` (and the `J_perp / J` used) next to its results, and
`equipoise.software_provenance()` for the engine version, since engine changes move such results.
