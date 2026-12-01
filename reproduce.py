"""Reproduce the two black-hole orbit examples in Yuan & Minazzoli."""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
os.environ.setdefault("MPLBACKEND", "Agg")
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"  # Six-parameter linear algebra; avoid oversubscription.


def main():
    from paper.inference import compute_correlation, compute_profile
    from paper.physics import run_physics
    from paper.figures import run_figures
    from paper.report import write_report

    start = perf_counter()
    print("When error bars appear to rule out the right theory", flush=True)
    print("Two fixed ER data sets. Starting from the archived six-parameter fits.", flush=True)
    with TemporaryDirectory(prefix=".reproduce-", dir=ROOT) as temp:
        work = Path(temp)
        profiles = {}
        for i, case in enumerate(("W046", "case53"), 1):
            print(f"[{i}/5] Refitting the RN precession profile for {case} ...", flush=True)
            profiles[case] = compute_profile(ROOT, work, case)
            print(f"      Finished {case} after {perf_counter() - start:.0f} s total.", flush=True)
        print("[3/5] Computing the W046 residual Jacobian and Pearson matrix ...", flush=True)
        corr = compute_correlation(ROOT, work)
        print("[4/5] Evaluating the 2PN formula, full geodesic integrals and charge bound ...", flush=True)
        physics = run_physics(ROOT, work, profiles)
        print("[5/5] Drawing the figures, checking the numerical results and writing the report ...", flush=True)
        coordinates = run_figures(ROOT, work, profiles, physics)
        summary = write_report(work, profiles, physics, coordinates, corr)

        # Publish only a completed calculation. Put the reader's index in place last.
        output = ROOT / "output"
        files = sorted((p for p in work.rglob("*") if p.is_file()), key=lambda p: p == work / "index.html")
        for src in files:
            dest = output / src.relative_to(work)
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(src, dest)
    print(summary)
    print(f"Completed in {perf_counter() - start:.1f} s. Open {output / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
