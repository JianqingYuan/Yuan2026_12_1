"""A fit and the two functions needed to profile its derived precession."""
from collections.abc import Callable, Mapping, Sequence
from typing import Optional

import numpy as np


class FitProblem:
    """Callbacks receive a parameter vector in the order of names.

    advance returns radians per radial period. Supply standardized residuals
    or the original raw chi-square (twice the negative log likelihood up to a
    constant for a fixed Gaussian covariance). Bounds must be finite.
    """
    def __init__(self, *, names: Sequence[str], best, bounds,
                 advance: Callable, residuals: Optional[Callable] = None,
                 chi2: Optional[Callable] = None, reference_chi2=None,
                 metadata: Optional[Mapping] = None, independent_advance: Optional[Callable] = None):
        self.names = tuple(names)
        self.best = np.array(best, dtype=float, copy=True)
        intervals = np.array(bounds, dtype=float, copy=True)
        n = len(self.names)
        if not n or len(set(self.names)) != n or any(
                not isinstance(name, str) or not name for name in self.names):
            raise ValueError("Provide unique, nonempty parameter names.")
        if self.best.shape != (n,) or intervals.shape != (n, 2):
            raise ValueError("best and bounds must match the number of names.")
        self.lower = intervals[:, 0].copy()
        self.upper = intervals[:, 1].copy()
        if not np.all(np.isfinite(intervals)) or not np.all(np.isfinite(self.best)):
            raise ValueError("Finite parameters and bounds are required.")
        if np.any(self.lower > self.upper) or not np.any(self.lower < self.upper):
            raise ValueError("Bounds must be ordered with at least one free parameter.")
        if np.any(self.best < self.lower) or np.any(self.best > self.upper):
            raise ValueError("The optimum lies outside the supplied bounds.")
        for arr in (self.best, self.lower, self.upper):
            arr.setflags(write=False)
        if (chi2 is None) == (residuals is None):
            raise ValueError("Supply exactly one of residuals and chi2.")
        self.residuals = (None if residuals is None else
                          lambda theta: np.asarray(residuals(theta), dtype=float).ravel())
        self.advance = advance
        self.independent_advance = independent_advance
        self._objective = chi2
        self.reference_chi2 = None if reference_chi2 is None else float(reference_chi2)
        if self.reference_chi2 is not None and not np.isfinite(self.reference_chi2):
            raise ValueError("reference_chi2 must be finite.")
        self.metadata = dict(metadata or {})

    def chi2(self, theta):
        if self._objective is not None:
            return float(self._objective(theta))
        r = np.asarray(self.residuals(theta), dtype=float).ravel()
        if not r.size:
            raise ValueError("Empty residual vector.")
        return float(r @ r)
