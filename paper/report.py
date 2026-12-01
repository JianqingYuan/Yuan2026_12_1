"""Assemble the figures, tables and numerical results from this run."""

import csv
from html import escape
import json
import math
import platform

import matplotlib
import mpmath
import numpy as np
import scipy


TITLE = "When error bars appear to rule out the right theory"


def html_table(headings, rows):
    head = "".join(f'<th scope="col">{escape(str(h))}</th>' for h in headings)
    body = []
    for label, *cells in rows:
        values = "".join(f"<td>{escape(str(value))}</td>" for value in cells)
        body.append(f'<tr><th scope="row">{escape(str(label))}</th>{values}</tr>')
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def csv_as_table(path, precision=None):
    with path.open(encoding="utf-8", newline="") as stream:
        headings, *rows = csv.reader(stream)
    if precision is not None:
        labels = {"parameter": "Parameter", "rho0": "ρ₀", "drho_dt0": "ρ̇₀", "phi0": "φ₀", "dphi_dt0": "φ̇₀"}
        headings = [labels.get(name, name) for name in headings]
        rows = [[labels.get(name, name), *(f"{float(x):.{precision}f}" for x in values)] for name, *values in rows]
    else:
        def display(value):
            if value.startswith("["):
                return "[" + ", ".join(f"{n:.7g}" for n in json.loads(value)) + "]"
            return f"{float(value):.7g}"
        rows = [[name.replace("M_star", "M⋆"), *(display(x) for x in values)] for name, *values in rows]
    return html_table(headings, rows)


def verify_results(profiles, physics, coords, corr):
    # Independent reference values from the manuscript. These are only used
    # for the checks, never to construct a figure, a fitted value, or a table.
    weak, strong = physics["W046"], physics["case53"]
    checks = [
        ("Table I, W046 2PN difference (deg)", weak["generated"]["gap_2pn_deg"], 1.7272e-6, 5e-11),
        ("Table I, W046 full difference (deg)", weak["generated"]["gap_full_deg"], 1.7607e-6, 5e-11),
        ("Table I, case 53 2PN difference (deg)", strong["generated"]["gap_2pn_deg"], .0133, 5e-5),
        ("Table I, case 53 full difference (deg)", strong["generated"]["gap_full_deg"], .0769, 5e-5),
        ("W046 RN best-fit chi-squared", profiles["W046"]["center"]["chi2"], 199.2439, .002),
        ("W046 fitted 2PN difference / h_RN", weak["fitted_2pn_over_h"], 2.69627, .003),
        ("W046 apparent q upper bound", weak["apparent_q_upper_bound"], .660789, .0003),
        ("W046 generating ER–RN full difference / h_RN", weak["generated_full_over_h"], 2.75, .005),
        ("W046 generating ER versus fitted RN / h_RN", abs(weak["true_ER_minus_RN_fit_over_h"]), 1.25, .005),
        ("Case 53 fitted full difference / h_RN", strong["fitted_full_over_h"], 444., .5),
        ("Case 53 ER chi-squared", coords["chi2_ER"], 197.549, .00051),
        ("Case 53 RN chi-squared", coords["chi2_RN"], 197.196, .00051),
    ]
    for label, actual, target, tolerance in checks:
        if not math.isclose(actual, target, rel_tol=0, abs_tol=tolerance):
            raise ValueError(f"{label}: computed {actual}, expected {target} within {tolerance}")
    printed = [
        [1.000, -.089, .880, .111, -.157, .465],
        [-.089, 1.000, -.031, .312, .826, -.431],
        [.880, -.031, 1.000, -.098, -.034, .049],
        [.111, .312, -.098, 1.000, .157, .021],
        [-.157, .826, -.034, .157, 1.000, -.457],
        [.465, -.431, .049, .021, -.457, 1.000],
    ]
    if not np.allclose(corr, printed, atol=0.0005, rtol=0):
        raise ValueError("The W046 local correlation matrix differs from the printed table.")
    if not (0 < coords["max_abs_separation_over_sigma"] <= .051) or coords["degrees_of_freedom"] != 196:
        raise ValueError("The case 53 coordinate comparison disagrees with the paper.")
    if abs(strong["true_ER_minus_RN_fit_over_h"]) >= .006:
        raise ValueError("The case 53 fitted RN advance lies outside the paper's stated offset from the generating ER advance.")


def write_report(output, profiles, physics, coords, corr):
    verify_results(profiles, physics, coords, corr)
    weak, strong = physics["W046"], physics["case53"]
    rows = []
    for case, profile in profiles.items():
        rows.append([
            case, f"{math.degrees(profile['center']['angle_rad']):.12f}",
            f"{math.degrees(profile['lower']['error_rad']):.8g}",
            f"{math.degrees(profile['upper']['error_rad']):.8g}",
            f"{profile['center']['chi2']:.6f}",
        ])
    n_dof = coords["degrees_of_freedom"]
    summary = (
        f"W046: fitted 2PN gap / h_RN = {weak['fitted_2pn_over_h']:.5f}; "
        f"apparent q bound = {weak['apparent_q_upper_bound']:.6f}.\n"
        f"Case 53: fitted full-integral gap / h_RN = {strong['fitted_full_over_h']:.2f}; "
        f"chi2(ER) = {coords['chi2_ER']:.3f}, chi2(RN) = {coords['chi2_RN']:.3f} ({n_dof} dof).\n"
        f"Maximum ER-RN coordinate difference = {coords['max_abs_separation_over_sigma']:.6f} sigma."
    )
    run = {
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "matplotlib": matplotlib.__version__, "mpmath": mpmath.__version__},
        "orbits": physics, "case53_positions": coords,
        "W046_chi2_per_dof": weak["profile_reduced_chi2"],
        "W046_2pn_underestimate_percent": weak["generated_gap_2pn_underestimate_percent"],
        "profiles": {c: {"center_deg": math.degrees(p["center"]["angle_rad"]), "chi2": p["center"]["chi2"],
                          "h_minus_deg": math.degrees(p["lower"]["error_rad"]), "h_plus_deg": math.degrees(p["upper"]["error_rad"])}
                     for c, p in profiles.items()},
    }
    (output / "values.json").write_text(json.dumps(run, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    fitted_rows = []
    for label, key in [("M / M⋆", "M"), ("q", "q"), ("|Q| / M⋆", "abs_Q"),
                       ("p / M⋆", "p"), ("e", "e")]:
        fitted_rows.append([label, f"{weak['at_rn_fit'][key]:.10f}", f"{strong['at_rn_fit'][key]:.7f}"])
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{TITLE} | Reproduced results</title><style>
:root{{color-scheme:light}}*{{box-sizing:border-box}}body{{margin:0 auto;padding:36px 22px 64px;max-width:980px;color:#182a36;background:#fff;font:16px/1.5 system-ui,sans-serif}}h1,h2,h3{{font-family:Georgia,serif;line-height:1.15}}h1{{font-size:clamp(2rem,4vw,3rem);margin-bottom:8px}}h2{{margin:32px 0 12px}}h3{{margin:20px 0 8px}}a{{color:#12577c}}figure{{margin:16px 0}}figure img{{display:block;max-width:100%;height:auto;margin:auto}}figcaption,.meta{{color:#43586a}}table{{border-collapse:collapse;font-variant-numeric:tabular-nums;margin:8px 0 16px}}th,td{{padding:.42em .72em;border-bottom:1px solid #d6e0e5;text-align:right}}th:first-child{{text-align:left}}thead{{background:#edf3f6}}.scroll{{overflow-x:auto}}.results{{border-left:3px solid #236183;padding-left:16px}}hr{{border:0;border-bottom:1px solid #d6e0e5;margin:28px 0}}
</style><main><h1>{TITLE}</h1>
<p class="meta">An example with General and Entangled Relativity · Jianqing Yuan and Olivier Minazzoli</p>
<h2>Results from this run</h2><div class="results">
<p><b>W046.</b> At the RN-fitted parameters the 2PN difference is <b>{weak['fitted_2pn_over_h']:.5f} h<sub>RN</sub></b>.
Varying only the charge gives an apparent upper bound of <b>q ≲ {weak['apparent_q_upper_bound']:.6f}</b>. The generating ER orbit has q = {weak['generated']['q']:g}.</p>
<p><b>Case 53.</b> The full-integral difference at the RN-fitted parameters is <b>{strong['fitted_full_over_h']:.2f} h<sub>RN</sub></b>.
Allowing each theory its own fit to the same positions gives χ² = {coords['chi2_ER']:.3f} in ER and {coords['chi2_RN']:.3f} in RN, each with {n_dof} degrees of freedom.</p></div>
<p><a href="values.json">Numerical values (JSON)</a> · <a href="summary.txt">Short summary</a></p>
<h2>Table I · Generating parameters and advance differences</h2>
{csv_as_table(output / 'tables/table1_orbits.csv')}<a href="tables/table1_orbits.csv">Download Table I</a>
<p>At the W046 generating parameters, the 2PN calculation underestimates the ER–RN advance difference by
{weak['generated_gap_2pn_underestimate_percent']:.2f}% relative to the full geodesic integral.</p>
<h2>Figure 1 · Precession of the weak-field orbit</h2>
<figure><img src="figures/figure_1.png" alt="The 2PN and full ER and RN advances at the generating parameters, beside the RN precession profile"><figcaption>
The left panel compares the two theories at the generating mass, charge and turning points. The right panel refits the six RN parameters at fixed advance. <a href="figures/figure_1.pdf">Figure 1 (PDF)</a></figcaption></figure>
<h3>RN profile intervals</h3>
{html_table(["Orbit", "Centre (deg)", "Lower half-width (deg)", "Upper half-width (deg)", "Minimum χ²"],rows)}
<p>The article uses the larger half-width as h<sub>RN</sub>. Both profiles were recomputed. Fixed-angle points:
<a href="profiles/W046/profile.csv">W046</a> · <a href="profiles/case53/profile.csv">case 53</a>.</p>
<p>At the W046 generating parameters the full ER and RN advances differ by {weak['generated_full_over_h']:.2f} h<sub>RN</sub>.
Comparing the same generating ER orbit with the RN orbit fitted to its noisy positions reduces that difference to
{abs(weak['true_ER_minus_RN_fit_over_h']):.2f} h<sub>RN</sub>. The dotted line in the right panel shows this latter offset.</p>
<details><summary>RN-fitted parameters used in the fixed-parameter comparisons in Section IV</summary>
{html_table(["Quantity", "W046", "Case 53"], fitted_rows)}
<p>For W046, substituting the same RN-fitted parameters into both theories gives a 2PN difference of
{weak['at_rn_fit']['gap_2pn_deg']:.8e} degrees per radial period.</p></details>
<h2>Table II · W046 local Pearson correlation matrix</h2>
{csv_as_table(output / 'tables/table2_pearson.csv',3)}<a href="tables/table2_pearson.csv">Download Table II at full precision</a>
<h2 id="figure-2">Figure 2 · Two fits to the same strong-field positions</h2>
<figure><img src="figures/figure_2.png" alt="Case 53 positions in x (left) and y (right), with the ER and GR fits above and normalized residuals below"><figcaption>
At the same 101 observing times, the left and right columns show x(t) and y(t). The lower panels show
(observed − fitted)/σ for each theory. Across all 202 coordinates, the largest difference between the two
predictions is {coords['max_abs_separation_over_sigma']:.6f} σ, in {escape(str(coords['axis_at_max']))} at t/M<sub>⋆</sub> = {coords['time_at_max']:g}.
<a href="figures/figure_2.pdf">Figure 2 (PDF)</a></figcaption></figure>
<p>At the same RN-fitted parameters the full advances are {strong['at_rn_fit']['RN_full_deg']:.6f}° in RN
and {strong['at_rn_fit']['ER_full_deg']:.6f}° in ER, a difference of {strong['at_rn_fit']['gap_full_deg']:.6f}°.
The best-fit RN advance differs from the advance of the generating ER orbit by only
{abs(strong['true_ER_minus_RN_fit_over_h']):.5f} h<sub>RN</sub>. A separate ER fit to the positions gives q = {coords['q_ER']:.6f}.</p>
<p>The observational noise realization and the original six-parameter search results are supplied inputs. The residuals and χ² in this figure are evaluated from the archived predictions and the same measured coordinates.</p>
</main></html>"""
    (output / "index.html").write_text(html, encoding="utf-8")
    return summary
