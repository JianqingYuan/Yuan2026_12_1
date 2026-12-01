"""Optional reader for a B4 accepted fit (case.json and decision.json)."""

import json
from pathlib import Path

import numpy as np

from . import from_residuals


_NAMES = ("M", "q", "rho0", "drho_dt0", "phi0", "dphi_dt0")


def _require_fields(value, fields, item):
    if not isinstance(value, dict):
        raise ValueError(f"B4 {item} must be a JSON object.")
    for field in fields:
        if field not in value:
            raise ValueError(f"B4 {item} is missing {field}.")


def from_b4(directory, *, predict=None, step=None):
    """Estimate local correlations at the point and grid in a B4 certificate.

    The directory holds case.json and its accepted decision.json.
    Uses the original search widths as differentiation scales. Explicit step
    values are absolute perturbations in physical parameter units. If supplied,
    predict(model, named_parameters, times, integration) returns the (N, 2)
    array of fitted positions; otherwise the B4 Python source must be importable.
    A signed scientific contract also requires B4's native case normalization.
    The re-evaluated center must reproduce the archived objective within the
    declared absolute delta-chi2 tolerance, if present. The fallback tolerances
    are 1e-7 (relative) and 1e-8 (absolute).
    """
    folder = Path(directory)
    case = json.loads((folder / "case.json").read_text(encoding="utf-8-sig"))
    decision = json.loads((folder / "decision.json").read_text(encoding="utf-8-sig"))
    _require_fields(case, ("case_id", "fit_model", "fit_theory", "parameter_order", "bounds",
                           "times", "xy_observed", "residual_sigma"), "case")
    _require_fields(decision, ("certificate", "status", "scientific_checks_passed"), "decision")
    cert = decision["certificate"]
    _require_fields(cert, ("case_id", "passed", "selected_theta", "selected_grid", "selected_chi2"),
                    "certificate")
    if (decision.get("status") != "ACCEPTED"
            or decision.get("scientific_checks_passed") is not True
            or cert.get("passed") is not True):
        raise ValueError("The B4 fit must have an accepted scientific decision.")
    if case["case_id"] != cert["case_id"]:
        raise ValueError("B4 case and decision have different case IDs.")
    if cert.get("science_contract_sha256"):
        try:
            from general_spherical.history_acceptance import science_contract
            from general_spherical.provenance import digest
        except ModuleNotFoundError as exc:
            if exc.name != "general_spherical":
                raise
            raise ImportError("The B4 source directory must be on the Python path to verify "
                              "the signed science contract.") from exc
        if digest(science_contract(case)) != cert["science_contract_sha256"]:
            raise ValueError("B4 case data do not match the certificate's science contract.")
    evidence = cert.get("selected_evidence")
    if evidence is not None:
        for field in ("theta", "grid", "chi2", "record_sha256"):
            _require_fields(evidence, [field], "selected evidence")
            _require_fields(cert, ["selected_" + field], "certificate")
            if evidence[field] != cert["selected_" + field]:
                raise ValueError(f"Inconsistent B4 selected evidence for {field}.")

    names = tuple(case["parameter_order"])
    model = case["fit_model"]
    _require_fields(model, ["family"], "fit model")
    if names != _NAMES or model["family"] != case["fit_theory"]:
        raise ValueError("Unrecognized B4 parameter order or inconsistent fitted model.")
    _require_fields(case["bounds"], names, "bounds")
    limits = np.asarray([case["bounds"][name] for name in names], dtype=float)
    best = np.asarray(cert["selected_theta"], dtype=float)
    if limits.shape != (len(names), 2) or best.shape != (len(names),):
        raise ValueError("Invalid shape for B4 parameter bounds or best-fit point.")
    lower, upper = limits.T
    if (not np.isfinite(limits).all() or not np.isfinite(best).all()
            or np.any(best <= lower) or np.any(best >= upper)):
        raise ValueError("A two-sided local covariance needs a finite interior B4 point.")
    grid = cert["selected_grid"]
    _require_fields(grid, [], "selected grid")
    times = np.asarray(case["times"], dtype=float)
    xy = np.asarray(case["xy_observed"], dtype=float)
    sigma = float(case["residual_sigma"])
    if (times.ndim != 1 or not len(times) or xy.shape != (len(times), 2)
            or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or not np.isfinite(xy).all() or not np.isfinite(sigma) or sigma <= 0):
        raise ValueError("Invalid B4 observation times, positions, or residual sigma.")
    if predict is None:
        try:
            from general_spherical.models import predict
        except ModuleNotFoundError as exc:
            if exc.name not in {"general_spherical", "general_spherical.models"}:
                raise
            raise ImportError("Add the B4 source directory to the Python path, "
                              "or supply predict(model, parameters, times, integration).") from exc

    def residuals(theta):
        predicted = np.asarray(predict(model, dict(zip(names, theta)), times, grid), dtype=float)
        if predicted.shape != xy.shape or not np.isfinite(predicted).all():
            raise ValueError("B4 prediction must be a finite (N, 2) array.")
        return ((predicted - xy) / sigma).ravel()

    center = residuals(best)
    chi2 = float(center @ center)
    selected_chi2 = float(cert["selected_chi2"])
    rtol, atol = 1e-7, 1e-8
    criterion = case.get("precision_criterion", {})
    if criterion.get("kind") == "absolute_delta_chi2":
        _require_fields(criterion, ["tolerance"], "precision criterion")
        rtol, atol = 0.0, float(criterion["tolerance"])
        if not np.isfinite(atol) or atol <= 0:
            raise ValueError("Invalid B4 absolute chi2 tolerance.")
    if (not np.isfinite(chi2) or not np.isfinite(selected_chi2) or selected_chi2 < 0
            or not np.isclose(chi2, selected_chi2, rtol=rtol, atol=atol)):
        raise ValueError(f"Predictions give chi2={chi2:g} at the B4 best point; "
                         f"the certificate gives {selected_chi2:g}.")

    def checked_residuals(theta):
        return center if np.array_equal(theta, best) else residuals(theta)

    return from_residuals(checked_residuals, best, names=names, bounds=(lower, upper), step=step)
