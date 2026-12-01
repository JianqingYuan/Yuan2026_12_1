"""Reproduce the two paper figures from numerical results and archived positions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MultipleLocator, ScalarFormatter
import numpy as np


def _save(fig, destination, title, *, tight=False):
    kwargs = {"bbox_inches": "tight"} if tight else {}
    fig.savefig(destination.with_suffix(".pdf"), metadata={"Title": title, "CreationDate": None}, **kwargs)
    fig.savefig(destination.with_suffix(".png"), dpi=200, **kwargs)
    plt.close(fig)


def _figure1(fig_dir, report, advances):
    """Left: four absolute angles at the generating parameters. Right: RN fits."""
    settings = {"font.size": 10, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                "axes.spines.right": False, "axes.spines.top": False}
    with plt.rc_context(settings):
        fig, (angles, profile) = plt.subplots(
            1, 2, figsize=(11.05, 4.1), gridspec_kw={"width_ratios": [1.12, 1]},
            layout="constrained")
        angles.set_title(r"(a) Fixed $M,Q,p,e$", pad=12)
        for y, method in ((1, "2pn"), (0, "full")):
            rn = advances[f"RN_{method}_deg"]
            er = advances[f"ER_{method}_deg"]
            angles.plot([rn, er], [y, y], color="#787878", lw=1.2)
            for value, model, marker, color, offset in (
                (rn, "RN", "s", "#717171", -16), (er, "ER", "o", "#aa6513", 14)
            ):
                angles.plot(value, y, marker=marker, color=color, ms=5.5)
                angles.annotate(f"{model}  {value:.9f}°", (value, y), xytext=(0, offset),
                                textcoords="offset points", ha="center", va="center", fontsize=9)
        angles.set(ylim=(-.48, 1.46), yticks=[1, 0], yticklabels=["2PN", "Full integration"],
                   xlim=(.7095658, .70957735), xticks=[.709566, .709569, .709572, .709575],
                   xlabel=r"$\Delta\varpi$ (degrees per radial period)")
        angles.xaxis.set_major_formatter(FormatStrFormatter("%.6f"))

        center = report["center"]["angle_rad"]
        lower = -np.degrees(report["lower"]["error_rad"])
        upper = np.degrees(report["upper"]["error_rad"])
        points = sorted((np.degrees(row["angle_rad"] - center), row["delta_chi2"])
                        for row in report["curve"])
        profile.set_title("(b) RN profile after fitting all six parameters", pad=12)
        profile.axvspan(lower, upper, color="#2467a2", alpha=.09)
        profile.plot(*zip(*points), "o-", color="#2467a2", lw=1.1, ms=3, label="Fixed-angle refits")
        profile.axhline(report["threshold"], color="#666666", lw=.9, ls="--", label=r"$P=1$")
        profile.axvline(advances["ER_full_deg"] - np.degrees(center), color="#d88900", ls=":",
                        lw=1.5, label="ER true advance")
        profile.plot([lower, upper], [report["lower"]["delta_chi2"], report["upper"]["delta_chi2"]],
                     "o", mfc="white", mec="#2467a2", ms=6)
        profile.set(xlim=(-.84e-6, 1.04e-6), ylim=(-.05, 1.62),
                    ylabel=r"$P=\chi^2_{\rm profile}-\widehat{\chi}^2_{\rm RN}$",
                    xlabel=r"$\Delta\varpi-\widehat{\Delta\varpi}_{\rm RN}$ (degrees per radial period)")
        profile.xaxis.set_major_locator(MultipleLocator(.4e-6))
        formatter = ScalarFormatter(useMathText=True, useOffset=False)
        formatter.set_powerlimits((-6, -6))
        profile.xaxis.set_major_formatter(formatter)
        profile.legend(loc="upper left", fontsize=8, frameon=False)
        _save(fig, fig_dir/"figure_1", "W046: pericentre advances and RN profile", tight=True)


def _figure2(fig_dir, times, observed, dense, residual_er, residual_rn):
    """Show both coordinates of the same two fitted orbits and their residuals."""
    settings = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42,
                "font.size": 9, "axes.labelsize": 9, "axes.linewidth": .6}
    with plt.rc_context(settings):
        fig, axes = plt.subplots(2, 2, sharex=True, figsize=(7.05, 2.36),
                                 gridspec_kw={"height_ratios": [1.45, 1]})
        fig.subplots_adjust(left=.085, right=.985, bottom=.155, top=.855, wspace=.28, hspace=.07)
        er_color, rn_color = "#245779", "#b25220"
        for column, coord in enumerate(("x", "y")):
            positions, residuals = axes[:, column]
            positions.plot(dense["t"], dense[f"{coord}_er"], color=er_color, lw=1.35)
            positions.plot(dense["t"], dense[f"{coord}_rn"], color=rn_color, lw=1, ls=(0, (4, 3.5)))
            positions.plot(times, observed[:, column], "o", ms=2.4, mew=.36, mfc="white", mec="#383838")
            positions.set(ylim=(-34, 34), yticks=[-30, -15, 0, 15, 30], ylabel="$" + coord + r"/M_\star$")
            positions.text(.965, .92, ("(a)", "(b)")[column], va="top", ha="right",
                           transform=positions.transAxes, bbox={"facecolor": "white", "edgecolor": "none", "pad": .5})
            residuals.axhspan(-1, 1, color="#eeefef", lw=0)
            residuals.axhline(0, color="#858585", lw=.5)
            for values, marker, color in ((residual_er, "o", er_color), (residual_rn, "+", rn_color)):
                residuals.plot(times, values[:, column], marker, mfc="none", mec=color, mew=.65, ms=3.1)
            residuals.set(xlim=(-17, 1017), xticks=[0, 200, 400, 600, 800, 1000],
                          ylim=(-3.35, 3.35), yticks=[-3, 0, 3], xlabel=r"$t/M_\star$",
                          ylabel=rf"$({coord}_{{\rm obs}}-{coord}_{{\rm fit}})/\sigma$")
            residuals.yaxis.set_minor_locator(MultipleLocator(1))
            for ax in (positions, residuals):
                ax.tick_params(which="both", direction="in", top=True, right=True, pad=3)

        legend = [Line2D([], [], marker="o", color="#383838", lw=0, mfc="white", mew=.45, ms=3.2,
                         label="Mock positions"),
                  Line2D([], [], marker="o", color=er_color, lw=1.2, mfc="white", mew=.65, ms=3.6,
                         label="ER fit"),
                  Line2D([], [], marker="+", color=rn_color, lw=1, ls=(0, (4, 3.5)), ms=4, label="GR fit")]
        fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.52, .994), ncol=3, frameon=False,
                   columnspacing=2)
        _save(fig, fig_dir/"figure_2", "Case 53: both coordinates and normalized residuals")


def run_figures(root, output, profiles, physics):
    """Write Figures 1 and 2, returning case-53 statistics over both coordinates."""
    fig_dir = Path(output)/"figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _figure1(fig_dir, profiles["W046"], physics["W046"]["generated"])
    data = Path(root)/"data"/"case53"
    er_fit = json.loads((data/"er_fit.json").read_text(encoding="utf-8"))
    positions = np.genfromtxt(data/"positions.csv", delimiter=",", names=True)
    dense = np.genfromtxt(data/"dense_tracks.csv", delimiter=",", names=True)
    observed = np.column_stack((positions["x_obs"], positions["y_obs"]))
    er = np.column_stack((positions["x_er"], positions["y_er"]))
    rn = np.column_stack((positions["x_rn"], positions["y_rn"]))
    # Each time series uses one coordinate of the same joint fit.
    sigma = er_fit["sigma"]
    residual_er = (observed - er)/sigma
    residual_rn = (observed - rn)/sigma
    separation = np.abs(er - rn)/sigma
    row, column = np.unravel_index(np.argmax(separation), separation.shape)
    _figure2(fig_dir, positions["t"], observed, dense, residual_er, residual_rn)
    return {
        "chi2_ER": float(np.sum(residual_er**2)),
        "chi2_RN": float(np.sum(residual_rn**2)),
        "degrees_of_freedom": observed.size - len(er_fit["parameter_names"]),
        "max_abs_separation_over_sigma": float(separation[row, column]),
        "axis_at_max": ("x", "y")[column],
        "time_at_max": float(positions["t"][row]),
        "q_ER": er_fit["best"][er_fit["parameter_names"].index("q")],
    }
