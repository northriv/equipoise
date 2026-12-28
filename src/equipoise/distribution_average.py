# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
r"""
Averages of any computed quantity over distributions of its parameters, with a quadrature convergence check.

Typical uses: an inhomogeneous field magnitude (relative spread of a few percent), a spread of exchange constants,
g factors, strain or local temperature, the distribution of `nu_Q` or Knight shifts behind an NMR line, a powder
average over all directions, or a mosaic / misalignment spread of a crystal axis about its nominal direction.

* `quadrature_rule(spec, n)`: nodes and weights of one distribution (scalar or direction).
* `average_over_distributions(f, distributions)`: product quadrature over named parameters. It repeats the average
  with about twice as many nodes per parameter until the result stops changing (`rtol`), and reports how much it
  changed. A sharp feature narrower than the spread (a peak at a phase boundary averaged over a field spread) needs
  many more nodes than a smooth one; a fixed small node count can turn the quadrature points into fake peaks, which
  the check exposes.
* `convolve_sweep(x, y, ...)`: for a quantity already computed on a fine 1-D grid of the parameter that is spread
  (a field or temperature sweep), the average at each grid point as a convolution, with flags for a grid too coarse
  for the width and for weight lost past the ends of the grid.

Distribution specs (`kind` and its parameters):

* `"gaussian"`: `mean` and `sigma`, or `sigma_rel` (`sigma = sigma_rel * |mean|`); Gauss-Hermite nodes (above
  45 nodes, Gauss-Legendre on `mean +- 8 sigma`).
* `"uniform"`: `min`, `max`; Gauss-Legendre nodes.
* `"lognormal"`: `sigma_log` and `median` (or the arithmetic `mean`); Gauss-Hermite nodes in `ln x`.
* `"lorentzian"`: `center`, `hwhm`, `cutoff` (default 50: truncated at `center +- cutoff * hwhm` and renormalized);
  Gauss-Legendre nodes in `arctan((x - center) / hwhm)`, where the density is uniform.
* `"discrete"`: `values`, optional `weights`; exact, independent of the node count.
* `"sphere"`: powder average over all directions (unit 3-vectors); Gauss-Legendre in `cos(theta)` times `2n`
  equally spaced azimuths.
* `"cone"`: directions spread about `axis` with a Gaussian tilt of `sigma_deg` per tangent direction (density
  `exp(-theta^2 / (2 sigma^2)) sin(theta)`, cut at `6 sigma` or `pi`); Gauss-Legendre in `theta` times `2n` azimuths.

Pure NumPy.
"""

from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

__all__ = [
    "DistributionAverage",
    "SweepConvolution",
    "quadrature_rule",
    "average_over_distributions",
    "convolve_sweep",
]

_DIRECTION_KINDS = ("sphere", "cone")


def _kind(spec: Mapping[str, Any]) -> str:
    return str(spec.get("kind", "gaussian")).strip().lower()


def _unit(v: Sequence[float]) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(a))
    if n == 0.0:
        raise ValueError("axis must be a non-zero 3-vector")
    return a / n


def _frame(axis: np.ndarray) -> np.ndarray:
    """Columns (u, v, axis), right-handed and orthonormal."""
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = ref - float(ref @ axis) * axis
    u /= float(np.linalg.norm(u))
    return np.column_stack([u, np.cross(axis, u), axis])


_GH_MAX = 45   # above 45 nodes, switch to Gauss-Legendre on +-8 sigma so high-order refinements concentrate nodes in physical support


def _std_normal_rule(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Nodes `z` and weights for the standard normal distribution (Gauss-Hermite, or truncated Gauss-Legendre)."""
    if n <= _GH_MAX:
        x, w = np.polynomial.hermite.hermgauss(n)
        return math.sqrt(2.0) * x, w / math.sqrt(math.pi)
    x, w = np.polynomial.legendre.leggauss(n)
    z = 8.0 * x
    wz = 8.0 * w * np.exp(-0.5 * z * z)
    return z, wz / float(wz.sum())


def quadrature_rule(spec: Mapping[str, Any], n: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Nodes and weights (summing to 1) of one distribution with order `n`.

    Scalar kinds return nodes of shape `(m,)`; `"sphere"` and `"cone"` return unit vectors of shape `(m, 3)`.
    See the module docstring for the kinds and their parameters.
    """
    n = int(n)
    if n < 1:
        raise ValueError("n must be >= 1")
    kind = _kind(spec)
    if kind in ("gaussian", "normal"):
        mean = float(spec["mean"])
        if "sigma" in spec:
            sigma = float(spec["sigma"])
        elif "sigma_rel" in spec:
            sigma = float(spec["sigma_rel"]) * abs(mean)
        else:
            raise ValueError("gaussian needs 'sigma' or 'sigma_rel'")
        if sigma < 0.0:
            raise ValueError("sigma must be >= 0")
        if sigma == 0.0:
            return np.array([mean]), np.array([1.0])
        z, w = _std_normal_rule(n)
        return mean + sigma * z, w
    if kind == "uniform":
        lo, hi = float(spec["min"]), float(spec["max"])
        if hi < lo:
            raise ValueError("uniform needs min <= max")
        if hi == lo:
            return np.array([lo]), np.array([1.0])
        x, w = np.polynomial.legendre.leggauss(n)
        return 0.5 * (lo + hi) + 0.5 * (hi - lo) * x, 0.5 * w
    if kind == "lognormal":
        s = float(spec["sigma_log"])
        if "median" in spec:
            mu = math.log(float(spec["median"]))
        elif "mean" in spec:
            mu = math.log(float(spec["mean"])) - 0.5 * s * s
        else:
            raise ValueError("lognormal needs 'median' or 'mean'")
        if s == 0.0:
            return np.array([math.exp(mu)]), np.array([1.0])
        z, w = _std_normal_rule(n)
        return np.exp(mu + s * z), w
    if kind in ("lorentzian", "cauchy"):
        c, g = float(spec["center"]), float(spec["hwhm"])
        cut = float(spec.get("cutoff", 50.0))
        if g <= 0.0 or cut <= 0.0:
            raise ValueError("lorentzian needs hwhm > 0 and cutoff > 0")
        umax = math.atan(cut)
        x, w = np.polynomial.legendre.leggauss(n)
        return c + g * np.tan(umax * x), 0.5 * w
    if kind == "discrete":
        vals = np.asarray(spec["values"], dtype=np.float64).reshape(-1)
        wts = np.ones_like(vals) if spec.get("weights") is None else np.asarray(spec["weights"], dtype=np.float64).reshape(-1)
        if vals.size == 0 or wts.shape != vals.shape or np.any(wts < 0.0) or float(wts.sum()) <= 0.0:
            raise ValueError("discrete needs non-empty values and matching non-negative weights")
        return vals, wts / float(wts.sum())
    if kind == "sphere":
        ct, wt = np.polynomial.legendre.leggauss(n)
        phi = 2.0 * math.pi * np.arange(2 * n) / (2 * n)
        st = np.sqrt(np.maximum(0.0, 1.0 - ct * ct))
        vecs = np.stack([np.column_stack([st * math.cos(p), st * math.sin(p), ct]) for p in phi], axis=1).reshape(-1, 3)
        wts = np.repeat(0.5 * wt, 2 * n) / (2 * n)
        return vecs, wts
    if kind == "cone":
        axis = _unit(spec["axis"])
        sig = math.radians(float(spec["sigma_deg"]))
        if sig < 0.0:
            raise ValueError("sigma_deg must be >= 0")
        if sig == 0.0:
            return axis[None, :], np.array([1.0])
        tmax = min(math.pi, 6.0 * sig)
        x, w = np.polynomial.legendre.leggauss(n)
        th = 0.5 * tmax * (x + 1.0)
        dens = 0.5 * tmax * w * np.exp(-0.5 * (th / sig) ** 2) * np.sin(th)
        phi = 2.0 * math.pi * np.arange(2 * n) / (2 * n)
        local = np.stack([np.column_stack([np.sin(th) * math.cos(p), np.sin(th) * math.sin(p), np.cos(th)]) for p in phi],
                         axis=1).reshape(-1, 3)
        wts = np.repeat(dens, 2 * n)
        return local @ _frame(axis).T, wts / float(wts.sum())
    raise ValueError(f"unknown distribution kind {kind!r}")


@dataclass(frozen=True)
class DistributionAverage:
    """Result of `average_over_distributions`.

    `mean` has the shape of the callable's output (an array, or a dict of arrays when the callable returns a mapping).
    `n_nodes` is the order per distribution of the last (finest) average; `max_relative_change` compares it with the
    previous order, as `max |finest - previous| / max |finest|` over all outputs (absolute when the output is zero).
    `history` lists `(n_nodes, max_relative_change)` for each comparison made.
    """

    mean: Any
    n_nodes: int
    n_evaluations: int
    max_relative_change: float
    converged: bool
    history: Tuple[Tuple[int, float], ...]


def _as_arrays(out: Any) -> Tuple[bool, Dict[str, np.ndarray]]:
    if isinstance(out, Mapping):
        return True, {str(k): np.asarray(v, dtype=np.float64) for k, v in out.items()}
    return False, {"": np.asarray(out, dtype=np.float64)}


def _average_once(
    fn, base, items, n, *, track_variation: bool = False
) -> Tuple[Dict[str, np.ndarray], bool, int, List[bool], List[int]]:
    rules = [quadrature_rule(spec, n) for _, spec in items]
    rule_lens = [len(r[1]) for r in rules]
    acc: Dict[str, np.ndarray] | None = None
    is_map = False
    count = 0
    varied = [False] * len(items)
    refs: List[Dict[Tuple[int, ...], Dict[str, np.ndarray]]] = [{} for _ in items] if track_variation else []
    for combo in itertools.product(*[range(L) for L in rule_lens]):
        params = dict(base)
        weight = 1.0
        for (name, _), (nodes, wts), idx in zip(items, rules, combo):
            params[name] = nodes[idx].copy() if nodes.ndim == 2 else float(nodes[idx])
            weight *= float(wts[idx])
        is_map, vals = _as_arrays(fn(params))
        count += 1
        if track_variation:
            for i in range(len(items)):
                if varied[i] or rule_lens[i] <= 1:
                    continue
                other_key = combo[:i] + combo[i + 1:]
                if combo[i] == 0:
                    refs[i][other_key] = vals
                else:
                    ref_vals = refs[i].get(other_key)
                    if ref_vals is not None:
                        for k, v in vals.items():
                            if not np.array_equal(v, ref_vals[k]):
                                varied[i] = True
                                refs[i].clear()
                                break
        if acc is None:
            acc = {k: weight * v for k, v in vals.items()}
        else:
            if vals.keys() != acc.keys():
                raise ValueError("the callable must return the same keys at every node")
            for k, v in vals.items():
                acc[k] = acc[k] + weight * v
    return acc or {}, is_map, count, varied, rule_lens


def _change(fine: Dict[str, np.ndarray], coarse: Dict[str, np.ndarray]) -> float:
    worst = 0.0
    for k, f in fine.items():
        c = coarse[k]
        if f.size == 0:
            continue
        if np.any(~np.isfinite(f)) or np.any(~np.isfinite(c)):
            return float("nan")
        d = float(np.max(np.abs(f - c)))
        scale = float(np.max(np.abs(f)))
        val = d / scale if scale > 0.0 else d
        if not math.isfinite(val):
            return float("nan")
        if val > worst:
            worst = val
    return worst


def _center_value(spec: Mapping[str, Any]) -> Any:
    kind = _kind(spec)
    if kind in ("gaussian", "normal"):
        return float(spec["mean"])
    if kind == "uniform":
        return 0.5 * (float(spec["min"]) + float(spec["max"]))
    if kind == "lognormal":
        if "median" in spec:
            return float(spec["median"])
        s = float(spec["sigma_log"])
        return float(spec["mean"]) * math.exp(-0.5 * s * s)
    if kind in ("lorentzian", "cauchy"):
        return float(spec["center"])
    if kind == "discrete":
        vals = np.asarray(spec["values"], dtype=np.float64).reshape(-1)
        return float(vals[0])
    if kind == "sphere":
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if kind == "cone":
        return _unit(spec["axis"])
    raise ValueError(f"unknown distribution kind {kind!r}")


def _std_normal_dense_probe(n_core: int = 534, n_tail: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """Dense midpoint rule on [-4, 4] (spacing ~0.015 sigma) plus Gauss-Legendre tails on [-8, -4] and [4, 8]."""
    dz = 8.0 / float(n_core)
    z_core = -4.0 + (np.arange(n_core, dtype=np.float64) + 0.5) * dz
    w_core = dz * np.exp(-0.5 * z_core * z_core)
    x_gl, w_gl = np.polynomial.legendre.leggauss(n_tail)
    z_lo = -6.0 + 2.0 * x_gl
    w_lo = 2.0 * w_gl * np.exp(-0.5 * z_lo * z_lo)
    z_hi = 6.0 + 2.0 * x_gl
    w_hi = 2.0 * w_gl * np.exp(-0.5 * z_hi * z_hi)
    z = np.concatenate([z_lo, z_core, z_hi])
    w = np.concatenate([w_lo, w_core, w_hi])
    return z, w / float(w.sum())


def _dense_probe_rule_1d(spec: Mapping[str, Any], n_core: int = 534) -> Tuple[np.ndarray, np.ndarray] | None:
    kind = _kind(spec)
    if kind in ("gaussian", "normal"):
        mu = float(spec["mean"])
        if "sigma" in spec:
            sig = float(spec["sigma"])
        elif "sigma_rel" in spec:
            sig = float(spec["sigma_rel"]) * abs(mu)
        else:
            return None
        if sig <= 0.0:
            return None
        z, w = _std_normal_dense_probe(n_core=n_core)
        return mu + sig * z, w
    if kind == "uniform":
        lo = float(spec["min"])
        hi = float(spec["max"])
        if hi <= lo:
            return None
        dx = (hi - lo) / float(n_core)
        x = lo + (np.arange(n_core, dtype=np.float64) + 0.5) * dx
        return x, np.full(n_core, 1.0 / float(n_core), dtype=np.float64)
    if kind in ("lorentzian", "cauchy"):
        c = float(spec["center"])
        g = float(spec["hwhm"])
        cut = float(spec.get("cutoff", 50.0))
        if g <= 0.0 or cut <= 0.0:
            return None
        umax = math.atan(cut)
        du = (2.0 * umax) / float(n_core)
        u = -umax + (np.arange(n_core, dtype=np.float64) + 0.5) * du
        return c + g * np.tan(u), np.full(n_core, 1.0 / float(n_core), dtype=np.float64)
    if kind == "lognormal":
        s = float(spec["sigma_log"])
        if s <= 0.0:
            return None
        if "median" in spec:
            mu = math.log(float(spec["median"]))
        elif "mean" in spec:
            mu = math.log(float(spec["mean"])) - 0.5 * s * s
        else:
            return None
        z, w = _std_normal_dense_probe(n_core=n_core)
        return np.exp(mu + s * z), w
    return None


def _eval_weighted_1d(
    fn, base: Mapping[str, Any], name: str, nodes: np.ndarray, weights: np.ndarray
) -> Tuple[Dict[str, np.ndarray], int]:
    acc: Dict[str, np.ndarray] | None = None
    count = 0
    for xp, wp in zip(nodes, weights):
        p_try = dict(base)
        p_try[name] = float(xp)
        _, vals = _as_arrays(fn(p_try))
        count += 1
        w = float(wp)
        if acc is None:
            acc = {k: w * v for k, v in vals.items()}
        else:
            for k, v in vals.items():
                acc[k] = acc[k] + w * v
    return acc or {}, count


def average_over_distributions(
    fn: Callable[[Dict[str, Any]], Any],
    distributions: Mapping[str, Mapping[str, Any]],
    *,
    base_params: Mapping[str, Any] | None = None,
    n_nodes: int = 7,
    check_convergence: bool = True,
    rtol: float = 1.0e-3,
    atol: float = 0.0,
    max_nodes: int | None = None,
    warn: bool = True,
) -> DistributionAverage:
    r"""
    Average `fn(params)` over independent distributions of the named parameters (product quadrature).

    `fn` receives a dict: `base_params` updated with one node per distribution (a float, or a unit 3-vector for
    `"sphere"` / `"cone"`), and returns a number, an array, or a mapping of arrays (same keys and shapes at every
    node). Each average costs `prod_i m_i(n)` evaluations, `m_i(n) = n` for scalar kinds and `2 n^2` for directions.

    With `check_convergence` the order is raised `n -> 2n - 1 -> ...` until two successive averages agree within
    `rtol` (relative to the largest output) or `atol`, or `max_nodes` is passed, and then verified against an
    independent dense shifted 1-D grid (~566 points per continuous scalar distribution) so unresolved narrow peaks
    are not falsely certified as converged; `converged` reports the outcome and, with `warn`, a `RuntimeWarning` is
    issued when it fails or when varying a distribution parameter produces zero output change. Without it, one
    average at `n_nodes` is returned with `max_relative_change = nan`. A `"discrete"` distribution is exact at any
    order.
    """
    items = list(distributions.items())
    base = dict(base_params or {})
    n = max(1, int(n_nodes))
    eff_max_nodes = (
        int(max_nodes)
        if max_nodes is not None
        else (257 if (len(items) == 1 and _kind(items[0][1]) not in _DIRECTION_KINDS) else 129)
    )
    mean, is_map, total, varied_first, rule_lens_first = _average_once(
        fn, base, items, n, track_variation=True
    )
    if warn:
        for (p_name, _), did_vary, rlen in zip(items, varied_first, rule_lens_first):
            if rlen > 1 and not did_vary:
                warnings.warn(
                    f"varying distribution parameter {p_name!r} produced zero change in the output; "
                    f"the parameter name may be misspelled/unused or a narrow peak may have been missed",
                    RuntimeWarning,
                    stacklevel=2,
                )
    history: List[Tuple[int, float]] = []
    change = float("nan")
    converged = not check_convergence
    if check_convergence:
        if not items or all(_kind(spec) == "discrete" for _, spec in items):
            change, converged = 0.0, True
            history.append((n, 0.0))
        while not converged:
            n_next = 2 * n - 1 if n > 1 else 3
            if n_next > eff_max_nodes:
                break
            fine, _, cnt, _, _ = _average_once(fn, base, items, n_next)
            total += cnt
            change = _change(fine, mean)
            history.append((n_next, change))
            all_finite = all(
                bool(np.all(np.isfinite(fine[k])) and np.all(np.isfinite(mean[k])))
                for k in fine
            )
            diff_ok = (
                all_finite
                and atol > 0.0
                and all(float(np.max(np.abs(fine[k] - mean[k]))) <= atol for k in fine)
            )
            mean, n = fine, n_next
            converged = all_finite and math.isfinite(change) and (change <= float(rtol) or diff_ok)
        # Scale-invariant guard against narrow unresolved features missed by coarse quadrature nodes:
        # compare against an independent dense shifted 1-D grid for each continuous scalar distribution.
        if converged and items:
            probe_tol = float(rtol)
            for idx_d, (p_name, p_spec) in enumerate(items):
                probe = _dense_probe_rule_1d(p_spec)
                if probe is None:
                    continue
                p_nodes, p_wts = probe
                if len(items) == 1 and n >= len(p_nodes):
                    continue
                if len(items) == 1:
                    slice_base = base
                    ref_slice = mean
                else:
                    slice_base = dict(base)
                    for j_other, (o_name, o_spec) in enumerate(items):
                        if j_other != idx_d:
                            slice_base[o_name] = _center_value(o_spec)
                    ref_slice, _, cnt_c, _, _ = _average_once(fn, slice_base, [(p_name, p_spec)], n)
                    total += cnt_c
                probe_mean, cnt_p = _eval_weighted_1d(fn, slice_base, p_name, p_nodes, p_wts)
                total += cnt_p
                probe_change = _change(probe_mean, ref_slice)
                probe_finite = all(
                    bool(np.all(np.isfinite(probe_mean[k])) and np.all(np.isfinite(ref_slice[k])))
                    for k in probe_mean
                )
                probe_atol_ok = (
                    probe_finite
                    and atol > 0.0
                    and all(float(np.max(np.abs(probe_mean[k] - ref_slice[k]))) <= atol for k in probe_mean)
                )
                if probe_finite and math.isfinite(probe_change):
                    change = max(change, probe_change)
                    if len(items) == 1:
                        mean = probe_mean
                if not probe_finite or not math.isfinite(probe_change) or (
                    probe_change > probe_tol and not probe_atol_ok
                ):
                    converged = False
                    if not probe_finite or not math.isfinite(probe_change):
                        change = float("nan")
                    break
        if not converged and warn:
            warnings.warn(
                f"distribution average not converged: relative change {change:.3g} at {n} nodes per distribution "
                f"(rtol {rtol:g}, max_nodes {eff_max_nodes}); the result may follow the quadrature points",
                RuntimeWarning,
                stacklevel=2,
            )
    out = dict(mean) if is_map else mean.get("", np.asarray(0.0))
    return DistributionAverage(mean=out, n_nodes=n, n_evaluations=total, max_relative_change=change,
                               converged=bool(converged), history=tuple(history))


@dataclass(frozen=True)
class SweepConvolution:
    """Result of `convolve_sweep`.

    `y` is the averaged sweep on the input grid. `edge_weight_lost[i]` is the fraction of the kernel at `x[i]` that
    falls outside the grid (the average there uses the renormalized remainder). `min_points_per_width` is the
    smallest kernel width (Gaussian `sigma` or Lorentzian `hwhm`) in units of the local grid spacing, and
    `under_resolved` is True when it is below the requested minimum.
    """

    x: np.ndarray
    y: np.ndarray
    edge_weight_lost: np.ndarray
    min_points_per_width: float
    under_resolved: bool


def convolve_sweep(
    x: Sequence[float],
    y: Sequence[float] | np.ndarray,
    *,
    sigma: float | None = None,
    sigma_rel: float | None = None,
    kind: str = "gaussian",
    hwhm: float | None = None,
    min_points_per_width: float = 3.0,
    warn: bool = True,
) -> SweepConvolution:
    r"""
    Average a sweep `y(x)` over a spread of its own parameter: `y_avg(x_i) = \int y(x') p(x' | x_i) dx'`.

    `x` must be increasing; `y` may carry extra trailing axes (`y.shape[0] == len(x)`). The kernel is a Gaussian of
    width `sigma` (absolute) or `sigma_rel * |x_i|` (relative, e.g. an inhomogeneous field), or a Lorentzian of
    half width `hwhm`, integrated with trapezoid weights on the grid and renormalized where it runs past the ends.
    Use it when `y` is already known on a grid fine compared with the width; `under_resolved` (and a warning, with
    `warn`) says when it is not.
    """
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 2 or ya.shape[0] != xa.size:
        raise ValueError("x needs >= 2 points and y.shape[0] == len(x)")
    if np.any(np.diff(xa) <= 0.0):
        raise ValueError("x must be strictly increasing")
    trap = np.empty_like(xa)
    trap[1:-1] = 0.5 * (xa[2:] - xa[:-2])
    trap[0], trap[-1] = 0.5 * (xa[1] - xa[0]), 0.5 * (xa[-1] - xa[-2])
    spacing = np.empty_like(xa)
    spacing[1:-1] = 0.5 * (xa[2:] - xa[:-2])
    spacing[0], spacing[-1] = xa[1] - xa[0], xa[-1] - xa[-2]
    k = str(kind).strip().lower()
    if k in ("gaussian", "normal"):
        if sigma is not None:
            widths = np.full_like(xa, float(sigma))
        elif sigma_rel is not None:
            widths = float(sigma_rel) * np.abs(xa)
        else:
            raise ValueError("gaussian needs sigma or sigma_rel")
    elif k in ("lorentzian", "cauchy"):
        if hwhm is None:
            raise ValueError("lorentzian needs hwhm")
        widths = np.full_like(xa, float(hwhm))
    else:
        raise ValueError(f"unknown kernel kind {kind!r}")
    lost = np.zeros_like(xa)
    flat = np.ascontiguousarray(ya, dtype=np.float64).reshape(xa.size, -1)
    res = np.empty_like(flat)
    for i, (xi, wi) in enumerate(zip(xa, widths)):
        if wi <= 0.0:
            res[i] = flat[i]
            continue
        t = (xa - xi) / wi
        if k in ("gaussian", "normal"):
            ker = np.exp(-0.5 * t * t) / (math.sqrt(2.0 * math.pi) * wi)
            inside = 0.5 * (math.erf((xa[-1] - xi) / (math.sqrt(2.0) * wi)) - math.erf((xa[0] - xi) / (math.sqrt(2.0) * wi)))
        else:
            ker = 1.0 / (math.pi * wi * (1.0 + t * t))
            inside = (math.atan((xa[-1] - xi) / wi) - math.atan((xa[0] - xi) / wi)) / math.pi
        wts = ker * trap
        res[i] = (wts @ flat) / float(wts.sum())
        lost[i] = max(0.0, 1.0 - inside)
    out = res.reshape(ya.shape)
    pos = widths > 0.0
    ppw = float(np.min(widths[pos] / spacing[pos])) if np.any(pos) else float("inf")
    under = ppw < float(min_points_per_width)
    if under and warn:
        warnings.warn(f"convolve_sweep: kernel width is only {ppw:.2g} grid spacings (< {min_points_per_width:g}); "
                      "refine the grid or use average_over_distributions", RuntimeWarning, stacklevel=2)
    return SweepConvolution(x=xa, y=out, edge_weight_lost=lost, min_points_per_width=ppw, under_resolved=bool(under))
