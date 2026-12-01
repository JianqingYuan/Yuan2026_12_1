"""Public entry points for external fits and for the archived orbit experiments."""
import math
import platform
import time

import numpy as np
import scipy

from .problem import FitProblem
from .profile import _coverage, profile_interval
from .readers import RN_CONVENTIONS
from .rn import PARAMETERS, RNOrbit


def profile_fit(problem, *, threshold=1.0, curve_points=9, seed=0, starts=(),
                delta_tolerance=None, verification_problem=None, check_advance=False,
                advance_atol_rad=1e-8):
    """Profile one fixed data set. All returned angles are in radians.

    verification_problem can evaluate the same observations and conventions
    with an independent integrator or stricter numerical accuracy.
    With check_advance, independently evaluate the fitted center and endpoints
    via problem.independent_advance. The angular tolerance is in radians.
    """
    begun = time.perf_counter()
    if check_advance and (not callable(problem.independent_advance)
                          or not math.isfinite(advance_atol_rad) or advance_atol_rad <= 0):
        raise ValueError("An independent_advance callback and a finite positive "
                         "advance_atol_rad are required for the requested angle check.")
    starts = tuple(np.asarray(v, dtype=float) for v in starts)
    tol = 0.03 * threshold if delta_tolerance is None else float(delta_tolerance)
    source_score = problem.chi2(problem.best)
    if not math.isfinite(source_score):
        raise ValueError("The source chi-square is nonfinite.")
    if problem.reference_chi2 is not None and abs(source_score - problem.reference_chi2) > tol:
        raise ValueError(f"Archived chi-square {problem.reference_chi2:.16g} and recomputed "
                         f"{source_score:.16g} disagree by more than {tol:g}. "
                         "Check the data, model, weights and numerical precision.")
    result = profile_interval(problem, threshold, curve_points=curve_points,
                              seed=seed, starts=starts, delta_tolerance=tol)
    result.update(schema="periapsis-profile-v1", version="0.1.1", angle_unit="rad",
                  parameter_names=list(problem.names), metadata=dict(problem.metadata),
                  source_fit=dict(theta=problem.best.tolist(),
                                  bounds=np.column_stack((problem.lower, problem.upper)).tolist()),
                  environment={"python": platform.python_version(), "numpy": np.__version__,
                               "scipy": scipy.__version__})
    result["diagnostics"].update(archived_chi2=problem.reference_chi2,
                                 recomputed_source_chi2=source_score, search_seed=int(seed),
                                 extra_starts=[v.tolist() for v in starts], curve_points=int(curve_points))
    if verification_problem is not None:
        if (verification_problem.names != problem.names or
                not np.array_equal(verification_problem.lower, problem.lower) or
                not np.array_equal(verification_problem.upper, problem.upper) or
                verification_problem.residuals is None):
            raise ValueError("Independent check requires matching names, bounds and standardized residuals.")
        _check_independent(result, verification_problem, tol)
    if check_advance:
        _check_angles(result, problem.independent_advance, advance_atol_rad)
    if result["status"] != "complete":
        result["coverage"] = _coverage(result, supplied_start_count=1+len(starts))
    result["diagnostics"]["elapsed_seconds"] = time.perf_counter() - begun
    return result


def _check_independent(result, check, tol):
    center = np.asarray(result["center"]["theta"])
    reference = np.asarray(check.residuals(center), dtype=float)
    if not reference.size or not np.all(np.isfinite(reference)):
        raise ValueError("The independent numerical model could not evaluate the center.")
    center_score = float(reference @ reference)
    center_ok = abs(center_score - result["center"]["chi2"]) <= tol
    verified = center_ok
    records = []
    for interval in result["intervals"]:
        for side in ("lower", "upper"):
            endpoint = interval[side]
            if endpoint["status"] not in ("crossing", "boundary_limited"):
                continue
            theta = np.asarray(endpoint["theta"])
            try:
                residuals = np.asarray(check.residuals(theta), dtype=float)
                if residuals.shape != reference.shape or not np.all(np.isfinite(residuals)):
                    raise ValueError("Incomplete independent residual vector")
                d = math.fsum((residuals - reference) * (residuals + reference))
                if not math.isfinite(d):
                    d = None
            except (ArithmeticError, ValueError):
                d = None
            passed = (d is not None and abs(d-endpoint["delta_chi2"]) <= tol and
                      (endpoint["status"] != "crossing" or abs(d-result["threshold"]) <= tol))
            records.append(dict(side=side, angle_rad=endpoint["angle_rad"],
                                delta_chi2=d, passed=bool(passed)))
            if not (passed and center_ok):
                endpoint.update(status="unresolved", error_rad=None,
                                reason="Independent numerical objective check failed.")
            verified = verified and passed
    result["diagnostics"]["independent_objective"] = dict(
        center_chi2=center_score, center_passed=bool(center_ok), endpoints=records,
        integration=check.metadata.get("profile_integration"))
    if not verified:
        result["status"] = "unresolved"


def _check_angles(result, independent_advance, atol):
    center = result["center"]
    # Include the narrower side of the center interval, and the width of any
    # remote interval whose center-to-endpoint distances could both be large.
    scales = []
    for interval in result["intervals"]:
        lo, hi = (interval[k]["angle_rad"] for k in ("lower", "upper"))
        if lo is not None and hi is not None:
            scales.append((hi-lo)/2)
            if lo <= center["angle_rad"] <= hi:
                scales.extend((center["angle_rad"]-lo, hi-center["angle_rad"]))
    tolerance = min([float(atol)] + [.01*s for s in scales if s > 0])

    def evaluate(point):
        entry = dict(angle_rad=point["angle_rad"], independent_rad=None,
                     difference_rad=None, passed=False)
        try:
            angle = float(independent_advance(np.asarray(point["theta"], dtype=float)))
            if not math.isfinite(angle):
                raise ValueError("Independent advance was nonfinite.")
            diff = angle - point["angle_rad"]
            entry.update(independent_rad=angle, difference_rad=diff,
                         passed=bool(abs(diff) <= tolerance))
        except (ArithmeticError, ValueError, RuntimeError) as exc:
            entry["reason"] = str(exc)
        return entry

    checked_center = evaluate(center)
    records = []
    passed = checked_center["passed"]
    for number, interval in enumerate(result["intervals"], start=1):
        for side in ("lower", "upper"):
            point = interval[side]
            if point["theta"] is None or point["angle_rad"] is None:
                continue
            entry = evaluate(point)
            records.append(dict(interval=number, side=side, **entry))
            passed = passed and entry["passed"]
            if (not entry["passed"] or not checked_center["passed"]) and point["status"] != "unresolved":
                point.update(status="unresolved", error_rad=None,
                             reason="Independent precession check failed.")
                point.pop("boundary_distance_rad", None)
    result["diagnostics"]["independent_advance"] = dict(
        center=checked_center, endpoints=records, tolerance_rad=tolerance,
        requested_atol_rad=atol, passed=passed)
    if not passed:
        result["status"] = "unresolved"


def problem_from_observations(fit, *, predict, advance, independent_advance=None):
    """Reuse archived data and bounds with the caller's prediction and precession.

    predict(named_parameters, times) returns an N by 2 array in the archive's
    coordinates. advance(named_parameters) returns radians per radial period.
    """
    def named(theta):
        return dict(zip(fit.names, theta, strict=True))

    def residuals(theta):
        predicted = np.asarray(predict(named(theta), fit.times), dtype=float)
        if predicted.shape != fit.observed.shape:
            raise ValueError("Prediction must match the original N by 2 observations.")
        return ((predicted - fit.observed) / fit.sigma).ravel()

    return FitProblem(names=fit.names, best=fit.best, bounds=np.column_stack((fit.lower, fit.upper)),
                      residuals=residuals, advance=lambda theta: advance(named(theta)),
                      independent_advance=(None if independent_advance is None else
                                           lambda theta: independent_advance(named(theta))),
                      reference_chi2=fit.source_chi2, metadata={
                          **fit.metadata, "model": fit.model, "model_spec": fit.model_spec,
                          "epochs": len(fit.times), "components": int(fit.observed.size),
                          "sigma_min": float(np.min(fit.sigma)), "sigma_max": float(np.max(fit.sigma)),
                          "source_integration": fit.integration})


def archive_problem(fit, *, verify=False):
    """Build the standalone neutral bound RN problem for a decoded archive."""
    spec = fit.model_spec
    if (str(spec.get("family", fit.model)).upper() != "RN" or spec.get("options") or
            set(fit.names) != set(PARAMETERS)):
        raise ValueError("The built-in archive backend supports neutral RN with its six "
                         "physical parameters. For another model supply a FitProblem.")
    if any(spec.get(key, "geodesic") not in ("geodesic", "base")
           for key in ("radius_frame", "display_frame")):
        raise ValueError("Unsupported RN archive frame.")
    for key, value in spec.get("conventions", {}).items():
        if RN_CONVENTIONS.get(key) != value:
            raise ValueError(f"RN archive convention requires a custom provider: {key}={value}")
    kw = dict(method="DOP853" if verify else "LSODA",
              rtol=3e-13 if verify else 3e-12, atol=3e-14 if verify else 3e-13)
    if fit.integration.get("max_step") is not None:
        kw["max_step"] = float(fit.integration["max_step"])
    for name in ("inner_stop_radius", "outer_stop_radius"):
        if fit.integration.get(name) is not None:
            kw[name] = float(fit.integration[name])
    if spec.get("automatic_horizon_factor") is not None:
        kw["automatic_horizon_factor"] = float(spec["automatic_horizon_factor"])
    orbit = RNOrbit(fit.times, spec.get("initial_time", 0.0), **kw)

    problem = problem_from_observations(
        fit, predict=lambda named, times: orbit.predict(named), advance=orbit.advance,
        independent_advance=orbit.advance_from_pericentres)
    problem.metadata["profile_integration"] = kw
    return problem


def profile_archive(path, *, model=None, **kwargs):
    """Read a supported archive, reproduce its objective and compute its interval."""
    from .readers import read_fit
    fit = read_fit(path, model=model)
    return profile_fit(archive_problem(fit), verification_problem=archive_problem(fit, verify=True),
                       **kwargs)
