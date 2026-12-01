"""Write the profile, numerical evidence and figure as one new directory."""
import csv
import json
import math
from pathlib import Path
import tempfile


def _sample_angle(point):
    return point["angle_rad"] if point["angle_rad"] is not None else point["target_rad"]


def write_report(result, directory):
    """Publish a complete report without overwriting existing results."""
    target = Path(directory).resolve()
    if target.exists():
        raise FileExistsError(f"Report directory already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".periapsis-", dir=target.parent) as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        (stage / "result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        with (stage / "profile.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["advance_rad", "advance_deg", "delta_chi2", "chi2", *result["parameter_names"]])
            for point in result["curve"]:
                angle = _sample_angle(point)
                writer.writerow([angle, math.degrees(angle),
                                 point["delta_chi2"], point["chi2"],
                                 *(point["theta"] or [None] * len(result["parameter_names"]))])
        _draw(result, stage / "profile.png")
        stage.rename(target)
    return target


def _draw(result, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7.2, 4.4), constrained_layout=True)
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    # Draw each explored component separately so gaps are never visually filled.
    intervals = result["intervals"]
    if len(intervals) == 1:
        points = result["curve"]
        ax.plot([math.degrees(_sample_angle(row)) for row in points],
                [math.nan if row["delta_chi2"] is None else row["delta_chi2"] for row in points],
                "o-", ms=3.5, color="#214e72", label="Fixed-angle fits")
    else:
        rows = [p for p in result["curve"] if p["delta_chi2"] is not None]
        ax.scatter([math.degrees(r["angle_rad"]) for r in rows],
                   [r["delta_chi2"] for r in rows], s=15, label="Fixed-angle fits")
    ax.axhline(result["threshold"], color="#535c65", linestyle="--",
               label=f"Threshold {result['threshold']:g}")
    ax.scatter(math.degrees(result["center"]["angle_rad"]), 0, marker="*", s=90,
               color="#24312b", label="Best fit", zorder=4)
    labels = set()
    for interval in intervals:
        for key in ("lower", "upper"):
            p = interval[key]
            if p["angle_rad"] is None or p["delta_chi2"] is None:
                continue
            label = {"crossing":"Threshold crossing", "boundary_limited":"Parameter bound",
                     "unresolved":"Unverified endpoint"}[p["status"]]
            marker = {"crossing":"o", "boundary_limited":"s", "unresolved":"x"}[p["status"]]
            ax.scatter(math.degrees(p["angle_rad"]), p["delta_chi2"], color="#ae472b", marker=marker,
                       s=37, zorder=3, label=label if label not in labels else "_nolegend_")
            labels.add(label)
    ax.set_xlabel("Periapsis advance per radial period (deg)")
    ax.set_ylabel(r"Profile $\Delta\chi^2$")
    ax.ticklabel_format(style="plain", useOffset=False, axis="x")
    ax.grid(alpha=.18)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=190)
