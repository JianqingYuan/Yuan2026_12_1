"""Local linearized uncertainty for a fit with known observation weights."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class FitCorrelationError(ValueError):
    """The supplied data do not define the requested parameter correlations."""


@dataclass(frozen=True)
class FitCorrelation:
    names: tuple[str, ...]
    covariance: np.ndarray
    correlation: np.ndarray
    jacobian_rank: int | None = None
    scaled_jacobian_condition: float | None = None

    @property
    def standard_errors(self):
        return np.sqrt(self.covariance.diagonal())

    def write_csv(self, path):
        """Write the correlation matrix in parameter order, with row and column labels."""
        with Path(path).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["parameter", *self.names])
            writer.writerows([name, *row] for name, row in zip(self.names, self.correlation))


def _real_array(value, label):
    if np.iscomplexobj(value):
        raise FitCorrelationError(f"{label} must contain real numbers")
    array = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(array)):
        raise FitCorrelationError(f"{label} contains non-finite values")
    return array


def _names(names, count):
    if names is None:
        return tuple(f"p{i}" for i in range(count))
    if isinstance(names, str):
        raise FitCorrelationError("Give a sequence of parameter names")
    names = tuple(names)
    if len(names) != count or any(not isinstance(s, str) or not s.strip() for s in names):
        raise FitCorrelationError("Supply one nonempty parameter name per column")
    if len(set(names)) != count:
        raise FitCorrelationError("Parameter names must be unique")
    return names


def from_covariance(covariance, *, names=None):
    """Normalize a supplied parameter covariance, retaining its original units and scale."""
    cov = _real_array(covariance, "Parameter covariance")
    if cov.ndim != 2 or not cov.shape[0] or cov.shape[0] != cov.shape[1]:
        raise FitCorrelationError("Parameter covariance must be a nonempty square matrix")
    names = _names(names, len(cov))
    if np.any(cov.diagonal() <= 0):
        raise FitCorrelationError("Every parameter needs positive variance to define its correlations")
    std = np.sqrt(cov.diagonal())
    cor = cov / std[:, None] / std[None, :]
    tol = 100 * len(names) * np.finfo(float).eps
    if not np.isfinite(cor).all() or not np.allclose(cor, cor.T, atol=tol, rtol=tol):
        raise FitCorrelationError("Covariance must be symmetric after scaling to correlations")
    cor = 0.5 * cor + 0.5 * cor.T
    if np.linalg.eigvalsh(cor)[0] < -tol:
        raise FitCorrelationError("Covariance must be positive semidefinite")
    np.clip(cor, -1, 1, out=cor)
    np.fill_diagonal(cor, 1)
    return FitCorrelation(names, cov.copy(), cor)


def from_jacobian(jacobian, *, names=None):
    """Estimate covariance and correlation from the whitened-residual Jacobian at an interior fit.

    Rows are scalar residuals; columns are free parameters in their supplied coordinates.
    The covariance is Gauss–Newton with the absolute noise scale supplied by the whitening.
    """
    jac = _real_array(jacobian, "Whitened Jacobian")
    if jac.ndim != 2 or min(jac.shape) == 0:
        raise FitCorrelationError("Whitened Jacobian must have residual rows and parameter columns")
    rows, cols = jac.shape
    names = _names(names, cols)
    maxima = np.max(np.abs(jac), axis=0)
    if np.any(maxima == 0):
        missing = ", ".join(names[i] for i in np.flatnonzero(maxima == 0))
        raise FitCorrelationError(f"Zero Jacobian column for {missing}; covariance is not identifiable")
    normalized = jac / maxima
    lengths = np.linalg.norm(normalized, axis=0)
    _, singular, vt = np.linalg.svd(normalized / lengths, full_matrices=False)
    rank = int(np.count_nonzero(singular > max(rows, cols) * np.finfo(float).eps * singular[0]))
    if rank < cols:
        raise FitCorrelationError(f"Jacobian has numerical rank {rank} for {cols} free parameters")
    factor = vt.T / singular
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        physical_factor = (factor / lengths[:, None]) / maxima[:, None]
        cov = physical_factor @ physical_factor.T
    if not np.isfinite(cov).all() or np.any(cov.diagonal() <= 0):
        raise FitCorrelationError("Covariance is outside floating-point range; rescale the parameter units")
    unit_rows = factor / np.linalg.norm(factor, axis=1)[:, None]
    cor = np.clip(unit_rows @ unit_rows.T, -1, 1)
    np.fill_diagonal(cor, 1)
    return FitCorrelation(names, cov, cor, rank, float(singular[0] / singular[-1]))


def _vector(value, size, label):
    arr = _real_array(value, label)
    if arr.ndim == 0:
        return np.full(size, float(arr))
    if arr.shape != (size,):
        raise FitCorrelationError(f"{label} must be a scalar or a vector of length {size}")
    return arr


def from_residuals(residuals, best, *, names=None, step=None, parameter_scale=None, bounds=None):
    """Estimate the Jacobian at best by centered differences, then call from_jacobian.

    residuals(theta) returns a one-dimensional, whitened residual vector for the same data.
    Bounds, if supplied, are (lower, upper). All fitted parameters must be free and interior.
    step is an absolute physical perturbation. Alternatively parameter_scale supplies typical
    parameter sizes for the automatic step. Scalars and per-parameter vectors are supported.
    """
    best = _real_array(best, "Best fit")
    if best.ndim != 1 or best.size == 0:
        raise FitCorrelationError("Best fit must be a nonempty parameter vector")
    size = len(best)
    names = _names(names, size)
    if step is not None and parameter_scale is not None:
        raise FitCorrelationError("Choose step or parameter_scale")
    lo, hi = np.full(size, -np.inf), np.full(size, np.inf)
    if bounds is not None:
        lo, hi = (np.broadcast_to(np.asarray(b, dtype=float), best.shape) for b in bounds)
        interior = (lo < best) & (best < hi)
        if not np.all(interior):
            affected = ", ".join(names[i] for i in np.flatnonzero(~interior))
            raise FitCorrelationError(f"Two-sided local covariance needs an interior fit; check bounds for {affected}")
    if step is None:
        if parameter_scale is None:
            scale = np.maximum(1, np.abs(best))
            bounded = np.isfinite(lo) & np.isfinite(hi)
            scale[bounded] = hi[bounded] - lo[bounded]
        else:
            scale = _vector(parameter_scale, size, "Parameter scale")
        h = np.minimum(np.cbrt(np.finfo(float).eps) * scale, 0.5 * np.minimum(best-lo, hi-best))
    else:
        h = _vector(step, size, "Step")
    if not np.isfinite(h).all() or np.any(h <= 0):
        raise FitCorrelationError("Finite-difference steps must be positive and finite")
    with np.errstate(over="ignore"):
        left, right = best-h, best+h
    if (not np.isfinite(left).all() or not np.isfinite(right).all() or
            np.any((left < lo) | (right > hi) | (left >= best) | (right <= best))):
        raise FitCorrelationError("Steps must give distinct, finite points inside the supplied bounds")
    base = _real_array(residuals(best.copy()), "Residuals at the best fit")
    if base.ndim != 1 or not base.size:
        raise FitCorrelationError("Return a nonempty vector of scalar whitened residuals")
    jac = np.empty((len(base), size))
    for i, name in enumerate(names):
        plus, minus = best.copy(), best.copy()
        plus[i], minus[i] = right[i], left[i]
        high = _real_array(residuals(plus), f"Residuals above {name}")
        low = _real_array(residuals(minus), f"Residuals below {name}")
        if high.shape != base.shape or low.shape != base.shape:
            raise FitCorrelationError(f"Residual shape changed while differentiating {name}")
        jac[:, i] = (high - low) / (right[i] - left[i])
    return from_jacobian(jac, names=names)
