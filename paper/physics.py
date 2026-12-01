"""Turning-point integrals and 2PN advances for the two orbits in the paper.

The integration coordinate and time are scaled by the orbit's Kepler mass
internally. The inputs/outputs use the same fixed units as the mock data;
all angles labelled _deg are degrees per radial period.
"""

import csv
import json
from pathlib import Path

import mpmath as mp


def number(x):
    """Use the recorded decimal value, including when a fit returned a float."""
    return mp.mpf(str(x))


def bisect(func, lo, hi):
    f_lo, f_hi = func(lo), func(hi)
    if f_lo == 0:
        return lo
    if f_hi == 0:
        return hi
    if f_lo * f_hi > 0:
        raise ValueError(f"No change of sign in [{lo}, {hi}].")
    for _ in range(190):
        middle = (lo + hi) / 2
        f_mid = func(middle)
        if f_mid == 0 or middle in (lo, hi):
            return middle
        if mp.sign(f_mid) == mp.sign(f_lo):
            lo, f_lo = middle, f_mid
        else:
            hi = middle
    return (lo + hi) / 2


def elements(mass, q, peri, apo):
    return {
        "M": mass,
        "q": q,
        "abs_Q": mass * q,
        "rho_peri": peri,
        "rho_apo": apo,
        "p": 2 * peri * apo / (peri + apo),
        "e": (apo - peri) / (apo + peri),
    }


def rn_fitted_elements(fit, generating):
    """Infer E²,L² from the RN six-vector, then find its two outer turning points."""
    theta = dict(zip(fit["names"], map(number, fit["theta"])))
    mass, q, rho = theta["M"], theta["q"], theta["rho0"]
    radial_rate, angular_rate = theta["drho_dt0"], theta["dphi_dt0"]

    def lapse(r):
        return 1 - 2 * mass / r + (mass * q / r) ** 2

    lapse0 = lapse(rho)
    ut_sq = 1 / (lapse0 - radial_rate**2 / lapse0 - (rho * angular_rate) ** 2)
    energy_sq = lapse0**2 * ut_sq
    angular_momentum_sq = (rho**2 * angular_rate) ** 2 * ut_sq

    def radial_potential(r):
        return energy_sq - lapse(r) * (1 + angular_momentum_sq / r**2)

    # In these two fits each turning radius is close to its generating value.
    # Bracketing the outer pair avoids selecting a strong-field inner root.
    peri, apo = [
        bisect(radial_potential, number("0.9") * r, number("1.1") * r)
        for r in (generating["rho_peri"], generating["rho_apo"])
    ]
    return elements(mass, q, peri, apo)


def quadrature_nodes(order):
    # r(chi) = midpoint - half_width*cos(chi) removes both endpoint singularities.
    z, w = mp.gauss_quadrature(order, "legendre")
    return [
        (mp.cos((u + 1) * mp.pi / 2), mp.sin((u + 1) * mp.pi / 2), weight * mp.pi / 2)
        for u, weight in zip(z, w)
    ]


def complete_orbit(model, orbit, nodes):
    """Return full pericentre advance in degrees and coordinate-time radial period."""
    mass, q = orbit["M"], orbit["q"]
    peri, apo = orbit["rho_peri"] / mass, orbit["rho_apo"] / mass
    if model == "ER":
        r_plus = 1 + mp.sqrt(1 - 11 * q * q / 12)
        r_minus = 13 * q * q / (12 * r_plus)

        def metric(r):
            base = 1 - r_minus / r
            return (1 - r_plus / r) * base ** (mp.mpf(11) / 13), r * r * base ** (
                mp.mpf(2) / 13
            )

        def inverse_radius(rho):
            if r_minus == 0:
                return rho
            return mp.findroot(
                lambda r: r * (1 - r_minus / r) ** (mp.mpf(1) / 13) - rho,
                (rho, rho + r_minus),
            )

        r_peri, r_apo = inverse_radius(peri), inverse_radius(apo)
    elif model == "RN":

        def metric(r):
            return 1 - 2 / r + (q / r) ** 2, r * r

        r_peri, r_apo = peri, apo
    else:
        raise ValueError(f"Unknown metric: {model}")

    aa, ap = metric(r_apo)[0], metric(r_peri)[0]
    ell_sq = (aa - ap) / (ap / peri**2 - aa / apo**2)
    energy_sq = ap * (1 + ell_sq / peri**2)
    azimuth, time = 0, 0
    for cosine, sine, weight in nodes:
        r = (r_apo + r_peri) / 2 - (r_apo - r_peri) * cosine / 2
        a, c = metric(r)
        radial = energy_sq - a * (1 + ell_sq / c)
        if radial <= 0:
            raise ValueError(
                f"No real bound orbit between the turning points in {model}."
            )
        measure = weight * (r_apo - r_peri) * sine / (2 * mp.sqrt(radial))
        azimuth += mp.sqrt(ell_sq) / c * measure
        time += mp.sqrt(energy_sq) / a * measure
    return mp.degrees(2 * azimuth - 2 * mp.pi), 2 * time * mass


def advances_2pn(q, mass_over_p, e):
    """RN and ER-minus-RN advance in radians through 2PN, Eqs. (7) and (8)."""
    r_plus_over_m = 1 + mp.sqrt(1 - 11 * q * q / 12)
    rn = mp.pi * (6 - q * q) * mass_over_p + mp.pi * mass_over_p**2 / 4 * (
        6 * (18 + e * e) - 2 * (24 + e * e) * q * q - q**4
    )
    gap = (
        mp.pi
        * q**4
        * mass_over_p**2
        / (24 * r_plus_over_m**2)
        * (4 * r_plus_over_m - 4 - e * e)
    )
    return rn, gap


def add_advances(orbit, nodes):
    rn, gap = advances_2pn(orbit["q"], orbit["M"] / orbit["p"], orbit["e"])
    orbit.update(
        RN_2pn_deg=mp.degrees(rn),
        ER_2pn_deg=mp.degrees(rn + gap),
        gap_2pn_deg=mp.degrees(gap),
    )
    for model in ("ER", "RN"):
        advance, period = complete_orbit(model, orbit, nodes)
        orbit[f"{model}_full_deg"] = advance
        orbit[f"{model}_radial_period"] = period
    orbit["gap_full_deg"] = orbit["ER_full_deg"] - orbit["RN_full_deg"]
    return orbit


def apparent_weak_charge_bound(fit, h):
    """Largest q passing Eq. (12) in W046 with the fitted M,p,e held fixed."""
    e = fit["e"]

    def gap_minus_half_width(q):
        return abs(mp.degrees(advances_2pn(q, fit["M"] / fit["p"], e)[1])) - h

    # The gap is positive over [0,1] and peaks at s=(2+e²)/6,
    # where s=sqrt(1-11q²/12). Check the descending branch as well.
    s_peak = (2 + e * e) / 6
    q_peak = mp.sqrt(12 * (1 - s_peak**2) / 11)
    if not (0 < q_peak < 1 and gap_minus_half_width(1) > 0):
        raise ValueError("The W046 single allowed charge interval is not applicable.")
    return bisect(gap_minus_half_width, mp.mpf(0), q_peak)


def calculate_case(config, profile, nodes):
    truth = {key: number(value) for key, value in config["generation"].items()}
    if "p" in truth:
        peri, apo = truth["p"] / (1 + truth["e"]), truth["p"] / (1 - truth["e"])
    else:
        peri, apo = truth["rho_peri"], truth["rho_apo"]
    generated = add_advances(elements(truth["M"], truth["q"], peri, apo), nodes)
    fit = add_advances(
        rn_fitted_elements(config["profile_centre_used_in_manuscript"], generated),
        nodes,
    )
    h_minus, h_plus = [
        mp.degrees(number(profile[side]["error_rad"])) for side in ("lower", "upper")
    ]
    h = max(h_minus, h_plus)
    center_deg = mp.degrees(number(profile["center"]["angle_rad"]))
    start, stop = map(number, config["observation_interval"])
    true_minus_center = generated["ER_full_deg"] - center_deg
    result = {
        "generated": generated,
        "at_rn_fit": fit,
        "time_start": start,
        "time_stop": stop,
        "observed_radial_periods": (stop - start) / generated["ER_radial_period"],
        "h_minus_deg": h_minus,
        "h_plus_deg": h_plus,
        "h_deg": h,
        "profile_center_deg": center_deg,
        "profile_chi2_min": profile["center"]["chi2"],
        "dof": 2 * config["number_of_epochs"] - 6,
        "generated_gap_2pn_underestimate_percent": 100
        * (1 - generated["gap_2pn_deg"] / generated["gap_full_deg"]),
        "generated_full_over_h": generated["gap_full_deg"] / h,
        "generated_2pn_over_h": generated["gap_2pn_deg"] / h,
        "fitted_full_over_h": fit["gap_full_deg"] / h,
        "fitted_2pn_over_h": fit["gap_2pn_deg"] / h,
        "true_ER_minus_RN_fit_deg": true_minus_center,
        "true_ER_minus_RN_fit_over_h": true_minus_center / h,
        "archived_RN_orbit_minus_recomputed_center_deg": fit["RN_full_deg"]
        - center_deg,
    }
    if config["id"] == "W046":
        result["apparent_q_upper_bound"] = apparent_weak_charge_bound(fit, h)
    result["profile_reduced_chi2"] = result["profile_chi2_min"] / result["dof"]
    return result


def run_physics(project_root, output, profiles):
    """Build Table 1 and the full-precision values cited in the text, using live profile widths."""
    project_root, output = Path(project_root), Path(output)
    with mp.workdps(55):
        nodes = quadrature_nodes(72)
        results = {}
        for case in ("W046", "case53"):
            config = json.loads(
                (project_root / "data" / case / "orbit.json").read_text(
                    encoding="utf-8"
                )
            )
            results[case] = calculate_case(config, profiles[case], nodes)
        # Preserve high precision through the differencing; ordinary JSON numbers suffice at output.
        serialized = json.dumps(results, indent=2, default=float, allow_nan=False)
    results = json.loads(serialized)
    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    (output / "orbit_calculations.json").write_text(serialized + "\n", encoding="utf-8")
    with (tables / "table1_orbits.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Quantity", "W046 (weak field)", "Case 53 (strong field)"])
        cases = [results[name] for name in ("W046", "case53")]
        for label, key in (
            ("Charge-to-mass ratio", "q"),
            ("Semilatus rectum / M_star", "p"),
            ("Eccentricity", "e"),
            ("Areal pericentre / M_star", "rho_peri"),
            ("Areal apocentre / M_star", "rho_apo"),
        ):
            writer.writerow([label, *[case["generated"][key] for case in cases]])
        writer.writerow(
            [
                "Time span t / M_star",
                *[f"[{case['time_start']}, {case['time_stop']}]" for case in cases],
            ]
        )
        for label, key in (
            ("2PN difference (deg)", "gap_2pn_deg"),
            ("Full integral difference (deg)", "gap_full_deg"),
        ):
            writer.writerow([label, *[abs(case["generated"][key]) for case in cases]])
    return results
