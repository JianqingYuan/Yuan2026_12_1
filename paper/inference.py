"""Recompute the RN profile likelihoods and the W046 local correlation matrix."""

import csv
import json
from pathlib import Path
import sys

# These are the paper's frozen, pure-Python sources. No fitted-orbit search
# package or installed copy of either library is required.
_PACKAGES = Path(__file__).resolve().parents[1] / "packages"
for package in ("periapsis-profile", "fit-correlation"):
    sys.path.insert(0, str(_PACKAGES / package / "src"))

from fit_correlation import from_residuals
from periapsis_profile import profile_archive
from periapsis_profile.readers import read_fit
from periapsis_profile.report import write_report
from periapsis_profile.rn import RNOrbit


def compute_profile(root, output, case):
    """Return the full independently recalculated profile and write its evidence."""
    relative = Path("data") / case / "rn_fit.json"
    source = Path(root) / relative
    settings = json.loads(source.read_text(encoding="utf-8"))["profile_settings"]
    result = profile_archive(
        source, model="RN", threshold=settings["threshold"],
        curve_points=settings["curve_points"], seed=settings["search_seed"],
        starts=settings["extra_starts"], delta_tolerance=settings["delta_tolerance"],
        check_advance=settings["check_advance"],
    )
    result["metadata"]["source"] = relative.as_posix()
    if result["status"] != "complete" or any(
        result[side]["status"] != "crossing" for side in ("lower", "upper")
    ):
        raise RuntimeError(f"No verified two-sided RN profile for {case}: {result['status']}")
    if any(point["delta_chi2"] is None for point in result["curve"]):
        raise RuntimeError(f"The {case} profile contains unverified curve points.")
    write_report(result, Path(output) / "profiles" / case)
    return result


def compute_correlation(root, output):
    """Table II from the 202 whitened residuals at the archived six-parameter RN fit."""
    fit = read_fit(Path(root) / "data" / "W046" / "rn_fit.json", model="RN")
    grid = fit.integration
    orbit = RNOrbit(
        fit.times, initial_time=fit.model_spec["initial_time"],
        method=grid["method"], max_step=grid["max_step"],
        rtol=grid["relative_tolerance"], atol=grid["absolute_tolerance"],
        automatic_horizon_factor=fit.model_spec["automatic_horizon_factor"],
    )

    def residuals(theta):
        coords = orbit.predict(dict(zip(fit.names, theta, strict=True)))
        return ((coords - fit.observed) / fit.sigma).ravel()

    # This point is the unconstrained source fit; the separate profile routine
    # freely refines its center before solving the fixed-advance endpoint fits.
    r = residuals(fit.best)
    if abs(float(r @ r) - fit.source_chi2) > 0.002:
        raise ValueError("The W046 RN forward model did not reproduce the archived objective.")
    estimate = from_residuals(
        residuals, fit.best, names=fit.names, bounds=(fit.lower, fit.upper),
        step=3e-6 * (fit.upper - fit.lower),
    )
    target = Path(output) / "tables" / "table2_pearson.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["parameter", *fit.names])
        for name, row in zip(fit.names, estimate.correlation, strict=True):
            writer.writerow([name, *row])
    return estimate.correlation
