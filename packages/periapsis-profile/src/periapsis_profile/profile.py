"""Profile a scalar orbital advance on a fixed weighted data set."""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
from scipy.optimize import minimize


def _squares_difference(r, base):
    return math.fsum((r - base) * (r + base))


class _Fit:
    """Use normalized box coordinates internally and physical vectors in callbacks."""

    def __init__(self, problem):
        self.problem = problem
        self.names = tuple(problem.names)
        self.lower, self.upper, self.best = (
            np.asarray(v, dtype=float) for v in (problem.lower, problem.upper, problem.best)
        )
        for v in (self.lower, self.upper, self.best):
            if v.shape != (len(self.names),) or not np.all(np.isfinite(v)):
                raise ValueError("Require finite matching physical vectors and parameter bounds")
        if np.any(self.best < self.lower) or np.any(self.best > self.upper):
            raise ValueError("Best fit outside the declared bounds")
        self.free = self.upper > self.lower
        self.width = (self.upper - self.lower)[self.free]
        self.source = self.normalized(self.best)
        self.has_residual = callable(getattr(problem, "residuals", None))
        self.residual = lru_cache(maxsize=512)(self._residual)
        self.absolute = lru_cache(maxsize=512)(self._absolute)
        self.angle = lru_cache(maxsize=1024)(self._angle)
        self.reference(self.source)
        self.source_score = self.baseline
        if not np.isfinite(self.angle(tuple(self.source))):
            raise ValueError("Source fit has no defined radial-period advance")

    def normalized(self, theta):
        theta = np.asarray(theta, dtype=float)
        if (theta.shape != self.best.shape or not np.all(np.isfinite(theta))
                or np.any(theta < self.lower) or np.any(theta > self.upper)):
            raise ValueError("Start must be a finite physical vector within the source bounds")
        return (theta[self.free] - self.lower[self.free]) / self.width

    def physical(self, z):
        x = self.lower.copy()
        x[self.free] += self.width * np.clip(z, 0, 1)
        return np.clip(x, self.lower, self.upper)

    def _residual(self, key):
        try:
            r = np.asarray(self.problem.residuals(self.physical(key)), dtype=float)
        except (ValueError, ArithmeticError):
            return None
        if r.ndim != 1 or r.size == 0 or not np.all(np.isfinite(r)):
            return None
        return r

    def _absolute(self, key):
        try:
            return float(self.problem.chi2(self.physical(key)))
        except (ValueError, ArithmeticError):
            return np.inf

    def _angle(self, key):
        try:
            return float(self.problem.advance(self.physical(key)))
        except (ValueError, ArithmeticError):
            return np.nan

    def reference(self, z):
        key = tuple(z)
        self.baseline = self.absolute(key)
        if not np.isfinite(self.baseline) or self.baseline < 0:
            raise ValueError("Invalid center chi-square")
        if self.has_residual:
            self.base_r = self.residual(key)
            if self.base_r is None or not np.isclose(
                self.base_r @ self.base_r, self.baseline, rtol=1e-11, atol=1e-9
            ):
                raise ValueError("Standardized residuals do not reproduce the center chi-square")

    def delta(self, z):
        if self.has_residual:
            r = self.residual(tuple(z))
            return np.inf if r is None else _squares_difference(r, self.base_r)
        return self.absolute(tuple(z)) - self.baseline

    def advance(self, z):
        return self.angle(tuple(z))


def _derivatives(fun, z, step):
    """Differentiate in admissible box directions, including exact parameter faces."""
    base = fun(z)
    columns = []
    for i, h in enumerate(step):
        lo, hi = z.copy(), z.copy()
        lo[i] = max(0., z[i] - h)
        hi[i] = min(1., z[i] + h)
        a = fun(lo) if lo[i] < z[i] else base
        b = fun(hi) if hi[i] > z[i] else base
        if a is None or not np.all(np.isfinite(a)):
            a, lo = base, z
        if b is None or not np.all(np.isfinite(b)):
            b, hi = base, z
        if hi[i] == lo[i] or a is None or b is None:
            raise ValueError("Cannot differentiate in the declared orbit domain")
        columns.append((b-a)/(hi[i]-lo[i]))
    return np.stack(columns, axis=-1)


class _Mode:
    """Local likelihood scales keep orbit time, mass and angle steps commensurate."""

    def __init__(self, fit, anchor, threshold, rng):
        self.fit, self.anchor, self.c = fit, anchor, threshold
        n = len(anchor)
        probe = np.full(n, 1e-5)
        if fit.has_residual:
            jac = _derivatives(lambda z: fit.residual(tuple(z)), anchor, probe)
            # An economy SVD on a tall matrix avoids constructing an observations² matrix.
            _, singular, vt = np.linalg.svd(jac, full_matrices=(jac.shape[0] < n))
            scales = np.ones(n)
            scales[:len(singular)] = 1 / np.maximum(1, singular / np.sqrt(threshold))
            self.transform = vt.T * scales
            self.step = np.clip(np.sqrt(threshold) * .004 / np.maximum(
                np.linalg.norm(jac, axis=0), 1), 1e-9, 1e-4)
        else:
            # Estimate a local chi-square Hessian for score-only fitters.
            # Use larger outer steps to resolve curvature above floating point noise.
            outer = np.full(n, 1e-3)
            H = _derivatives(lambda z: _derivatives(fit.delta, z, probe), anchor, outer)
            vals, vecs = np.linalg.eigh((H + H.T)/4.)
            self.transform = vecs * (1/np.sqrt(np.maximum(1., vals/threshold)))
            self.step = np.clip(.004/np.sqrt(np.maximum(1., np.diag(H)/(2*threshold))),
                                1e-9, 1e-4)
        self.origin_angle = fit.advance(anchor)
        grad = _derivatives(fit.advance, anchor, np.maximum(self.step, 1e-6))
        self.angle_scale = float(np.linalg.norm(grad @ self.transform))
        if self.angle_scale < 1e-10 * max(1., abs(self.origin_angle)):
            changes = [abs(fit.advance(self.z(row))-self.origin_angle)
                       for row in np.vstack((np.eye(n), -np.eye(n))) * .5]
            self.angle_scale = max([self.angle_scale] + [v for v in changes if np.isfinite(v)])
        self.angle_scale = max(self.angle_scale, np.finfo(float).eps)
        self.direction = rng.normal(size=n)
        self.direction /= np.linalg.norm(self.direction)
        # Scale each linear box row so its numerical size tracks its gradients.
        self.row_scale = np.maximum(np.max(np.abs(self.transform), axis=1), 1e-14)

    def z(self, w):
        return np.clip(self.anchor + self.transform @ w, 0., 1.)

    def coordinates(self, z):
        return np.linalg.solve(self.transform, z-self.anchor)

    def score(self, w):
        d = self.fit.delta(self.z(w))
        return d/self.c if np.isfinite(d) else 1e16

    def score_grad(self, w):
        z = self.z(w)
        if self.fit.has_residual:
            r = self.fit.residual(tuple(z))
            if r is None:
                raise ValueError("Undefined residual at optimizer trial")
            jac = _derivatives(lambda v: self.fit.residual(tuple(v)), z, self.step)
            return 2*(r @ jac) @ self.transform / self.c
        return _derivatives(self.fit.delta, z, self.step) @ self.transform / self.c

    def angle(self, w):
        return (self.fit.advance(self.z(w))-self.origin_angle)/self.angle_scale

    def angle_grad(self, w):
        return _derivatives(self.fit.advance, self.z(w), np.maximum(self.step, 1e-6)
                            ) @ self.transform / self.angle_scale

    def optimize(self, start, *, target=None, sign=None, free=False):
        F, G = self.score, self.score_grad
        gradient_matrix = self.transform/self.row_scale[:, None]
        def box(w):
            raw = self.anchor + self.transform @ w
            return np.r_[raw/self.row_scale, (1.-raw)/self.row_scale]
        constraints = [dict(type="ineq", fun=box,
                            jac=lambda w: np.vstack((gradient_matrix, -gradient_matrix)))]
        if target is not None:
            scaled = (target-self.origin_angle)/self.angle_scale
            constraints.append(dict(type="eq", fun=lambda w: self.angle(w)-scaled,
                                    jac=self.angle_grad))
        elif not free:
            constraints.append(dict(type="ineq", fun=lambda w: 1.-self.score(w),
                                    jac=lambda w: -self.score_grad(w)))
            F, G = lambda w: -sign*self.angle(w), lambda w: -sign*self.angle_grad(w)
        try:
            opt = minimize(F, self.coordinates(start), jac=G, method="SLSQP",
                           constraints=constraints, options=dict(maxiter=90, ftol=2e-7))
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            return None
        z = self.z(opt.x)
        raw = self.anchor + self.transform @ opt.x
        if (not np.all(np.isfinite(z)) or np.max(np.abs(raw-z)) > 1e-7
                or not np.isfinite(self.fit.delta(z)) or not np.isfinite(self.fit.advance(z))):
            return None
        # Status 8 is common at a converged active constraint. It may only be used
        # as a provisional point, verified independently before reporting an endpoint.
        if not opt.success and opt.status != 8:
            return None
        if target is not None and abs(self.fit.advance(z)-target) > max(
                2e-5*self.angle_scale, 50*np.spacing(max(1., abs(target)))):
            return None
        return z

    def bound_is_limiting(self, z, sign):
        g = sign * _derivatives(self.fit.advance, z, np.maximum(self.step, 1e-6))
        tol = np.maximum(2e-5*np.max(abs(g)), 1e-13)
        lo, hi = z < 2e-7, z > 1.-2e-7
        outward = ((lo & (g < -tol)) | (hi & (g > tol)))
        other_gradient = np.where(outward, 0., g)
        return bool(np.any(outward) and np.max(abs(other_gradient)) <= tol)


def _coverage(result, supplied_start_count):
    """Report the union in angle space only after the explored branches pass all checks."""
    ranges = None
    if result["status"] == "complete":
        ranges = []
        for low, high in sorted((interval["lower"]["angle_rad"], interval["upper"]["angle_rad"])
                                for interval in result["intervals"]):
            if ranges and low <= ranges[-1][1]:
                ranges[-1][1] = max(ranges[-1][1], high)
            else:
                ranges.append([low, high])
    return dict(scope="explored_branches_only", supplied_start_count=supplied_start_count,
                explored_branch_count=len(result["intervals"]),
                interval_count=None if ranges is None else len(ranges),
                angle_intervals_rad=ranges, global_search_certified=False)


def profile_interval(problem, threshold=1.0, *, curve_points=9, seed=0, starts=(),
                     delta_tolerance=None):
    """Profile a physical scalar advance in radians, relative to the best source fit.

    Optional starts are physical vectors in the source parameter order. Additional
    independently discovered likelihood basins should be supplied when available.
    Finite local searches do not certify absence of undiscovered disconnected modes.
    """
    threshold = float(threshold)
    tolerance = .03*threshold if delta_tolerance is None else float(delta_tolerance)
    starts = tuple(starts)
    result = _calculate_profile(problem, threshold, curve_points, seed, starts,
                                tolerance, reanchor=True)
    result["coverage"] = _coverage(result, supplied_start_count=1+len(starts))
    return result


def _calculate_profile(problem, threshold, curve_points, seed, starts, delta_tolerance,
                       *, reanchor):
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")
    if not 0 < delta_tolerance < .25*threshold:
        raise ValueError("delta_tolerance must be positive and below one quarter of threshold")
    if int(curve_points) != curve_points or curve_points < 3:
        raise ValueError("curve_points must be an integer >= 3")
    rng = np.random.default_rng(seed)
    fit = _Fit(problem)
    n = len(fit.source)
    if not n:
        raise ValueError("Source fit has no free parameters to profile")
    if not fit.has_residual and np.spacing(fit.baseline) >= delta_tolerance:
        raise ValueError("Absolute chi-square cannot resolve this threshold; supply standardized residuals")
    anchors = []
    for z in [fit.source, *(fit.normalized(x) for x in starts)]:
        if not np.isfinite(fit.delta(z)) or not np.isfinite(fit.advance(z)):
            continue
        mode = _Mode(fit, z, threshold, rng)
        opt = mode.optimize(z, free=True)
        if opt is not None and fit.delta(opt) < fit.delta(z):
            z = opt
        anchors.append(z)
    if not anchors:
        raise ValueError("No finite starting orbit with a defined precession")
    center = min(anchors, key=fit.delta)
    improvement = float(-fit.delta(center))
    fit.reference(center)
    def row(z):
        return dict(angle_rad=float(fit.advance(z)), chi2=float(fit.absolute(tuple(z))),
                    delta_chi2=float(fit.delta(z)), theta=fit.physical(z).tolist(),
                    active_bounds={name: ("lower" if value <= 2e-7 else "upper")
                                   for name, value in zip(np.asarray(fit.names)[fit.free], z)
                                   if value <= 2e-7 or value >= 1-2e-7})
    result_center = row(center)
    modes = []
    for z in [center] + anchors:
        if (fit.delta(z) <= threshold and not any(
            np.linalg.norm(m.coordinates(z)) < .04 for m in modes)):
            modes.append(_Mode(fit, z, threshold, rng))

    def fixed(angle, guesses, *, independent):
        matches = []
        for mode in modes:
            opts = [mode.z(.29*mode.direction)] if independent else []
            # Start separately from each local minimum, even when an endpoint witness exists.
            opts.append(mode.anchor)
            if not independent:
                opts = list(guesses) + opts
            for guess in opts:
                z = mode.optimize(guess, target=angle)
                if z is not None:
                    matches.append(z)
        return min(matches, key=fit.delta) if matches else None

    def locate_crossing(mode, sign, candidate):
        """Trace outwards and bisect a bracket of *profiled* scores, if available."""
        ref = mode.origin_angle
        width = mode.angle_scale
        if candidate is not None:
            seed_width = sign*(fit.advance(candidate)-ref)
            if seed_width > 0:
                width = seed_width
        low, high = 0., width
        prev = mode.anchor
        # A failure to fit at a test angle does not establish a likelihood bound.
        # Approach the last feasible point when the search goes outside the orbit domain.
        upper_limit = np.inf
        for _ in range(36):
            target = ref + sign*high
            z = fixed(target, [prev], independent=False)
            if z is None:
                upper_limit = min(upper_limit, high)
            elif abs(fit.delta(z)-threshold) <= .25*delta_tolerance:
                check = fixed(target, (), independent=True)
                if check is not None and abs(fit.delta(check)-threshold) <= delta_tolerance:
                    result = row(check)
                    result.update(status="crossing", error_rad=abs(fit.advance(check)-result_center["angle_rad"]),
                                  verified_delta_chi2=float(fit.delta(check)), method="bracketed_profile")
                    return result
                if check is None or fit.delta(check) >= fit.delta(z):
                    break
                prev = check
                if fit.delta(check) < threshold:
                    low = high
                else:
                    upper_limit = high
            elif fit.delta(z) < threshold:
                low, prev = high, z
            else:
                upper_limit, prev = high, z
            high = (low+upper_limit)*.5 if np.isfinite(upper_limit) else 2*high
            if high <= low or ref+sign*high == ref+sign*low:
                break
        return None

    def end(mode, sign):
        direct = [mode.optimize(mode.anchor, sign=sign),
                  mode.optimize(mode.z(sign*.35*mode.direction), sign=sign)]
        candidates = [z for z in direct if z is not None and
                      fit.delta(z) <= threshold + delta_tolerance and
                      sign*(fit.advance(z)-mode.origin_angle) >= -1e-5*mode.angle_scale]
        if not candidates:
            recovered = locate_crossing(mode, sign, None)
            if recovered is not None:
                return recovered
            return dict(status="unresolved", angle_rad=None, error_rad=None,
                        delta_chi2=None, theta=None, reason="direct optimization failed")
        z = max(candidates, key=lambda v: sign*fit.advance(v))
        target = fit.advance(z)
        independent = fixed(target, (), independent=True)
        result = row(z)
        result.update(status="unresolved", error_rad=None, verified_delta_chi2=None)
        if independent is None:
            recovered = locate_crossing(mode, sign, z)
            if recovered is not None:
                return recovered
            result["reason"] = "fixed-angle re-fit failed"
            return result
        # A lower constrained solution falsifies a proposed endpoint even if the
        # provisional direct point happened to give delta chi-square exactly c.
        d = fit.delta(independent)
        result["verified_delta_chi2"] = float(d)
        if abs(d-threshold) <= delta_tolerance and abs(fit.delta(z)-threshold) <= delta_tolerance:
            result["status"] = "crossing"
        elif (d < threshold and abs(fit.delta(z)-d) <= delta_tolerance
              and mode.bound_is_limiting(z, sign)):
            result["status"] = "boundary_limited"
        else:
            recovered = locate_crossing(mode, sign, z)
            if recovered is not None:
                return recovered
            result["reason"] = "direct endpoint and constrained threshold do not establish a crossing"
            return result
        result.update(row(independent))
        result["method"] = "direct_with_fixed_angle_check"
        distance = abs(result["angle_rad"]-result_center["angle_rad"])
        if result["status"] == "crossing":
            result["error_rad"] = distance
        else:
            result["boundary_distance_rad"] = distance
        return result

    intervals = [dict(lower=end(mode, -1), upper=end(mode, 1)) for mode in modes]
    lower = intervals[0]["lower"]
    upper = intervals[0]["upper"]
    curves = {}
    traces = []
    incomplete = []
    for mode, interval in zip(modes, intervals):
        values = {mode.origin_angle}
        for side in ("lower", "upper"):
            ep = interval[side]
            if ep["angle_rad"] is None:
                continue
            factor = 1.12 if ep["status"] == "crossing" else 1.
            samples = np.linspace(0., factor, max(2, (curve_points+1)//2))
            values.update(mode.origin_angle + samples*(ep["angle_rad"]-mode.origin_angle))
            values.add(ep["angle_rad"])
        for angle in sorted(values):
            key = float(angle)
            if key in curves:
                continue
            if angle == result_center["angle_rad"]:
                curves[key] = result_center
                continue
            adjacent = min(curves, key=lambda a: abs(a-key)) if curves else None
            guesses = [fit.normalized(curves[adjacent]["theta"])] if adjacent is not None and curves[adjacent]["theta"] is not None else []
            z = fixed(angle, guesses, independent=False)
            curves[key] = row(z) if z is not None else dict(
                angle_rad=None, chi2=None, delta_chi2=None, theta=None)
        ordered = sorted(float(v) for v in values)
        traces.append(ordered)
        for key in ordered:
            side = "lower" if key < mode.origin_angle else "upper"
            ep = interval[side]
            delta = curves[key]["delta_chi2"]
            if delta is None:
                incomplete.append(dict(angle_rad=key, reason="fixed-angle curve sample failed"))
                continue
            if key == mode.origin_angle or ep["status"] not in ("boundary_limited", "crossing"):
                continue
            outside = abs(key-mode.origin_angle) > abs(ep["angle_rad"]-mode.origin_angle)
            if (outside and ep["status"] == "crossing" and delta < threshold-delta_tolerance):
                incomplete.append(dict(angle_rad=key, reason="profile re-enters the allowed set beyond crossing"))
            elif not outside and delta > threshold+delta_tolerance:
                incomplete.append(dict(angle_rad=key, reason="profile has a gap inside this interval"))
    curve = [dict(curves[k], target_rad=k) for k in sorted(curves)]
    # An unexpectedly lower free-model solution invalidates a profile referenced
    # to the supplied center. Re-anchor once; do not substitute a negative curve.
    below = [r for r in curve if r["delta_chi2"] is not None and r["delta_chi2"] < -delta_tolerance]
    if below:
        best = min(below, key=lambda r: r["delta_chi2"])
        if reanchor:
            result = _calculate_profile(problem, threshold, curve_points, seed,
                                        starts+(best["theta"],), delta_tolerance,
                                        reanchor=False)
            result["diagnostics"]["reanchored_during_profiling"] = True
            return result
        raise ValueError(f"Lower baseline discovered during profiling; refit from theta={best['theta']}")
    ok = all(e["status"] in ("crossing", "boundary_limited")
             for v in intervals for e in v.values())
    return dict(status="complete" if ok and not incomplete else "unresolved", threshold=threshold,
                center=result_center, lower=lower, upper=upper, intervals=intervals,
                curve=curve, curve_segments=traces, diagnostics=dict(source_chi2=fit.source_score,
                    free_refit_improvement=improvement, constrained_modes=len(modes),
                    global_search_certified=False, delta_tolerance=delta_tolerance,
                    incomplete_curve_samples=incomplete,
                    reanchored_during_profiling=False))
