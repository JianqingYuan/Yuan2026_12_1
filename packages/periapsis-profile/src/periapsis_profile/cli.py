import argparse
from importlib import import_module
import json
import math
from pathlib import Path
import sys

from .api import profile_archive, profile_fit
from .report import write_report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Profile a single fitted orbit's periapsis advance.")
    parser.add_argument("source", type=Path, help="Fit archive, case directory or external fit file")
    parser.add_argument("-o", "--output", required=True, type=Path, help="New report directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--model", help="Fitted model in a multi-model archive (currently RN)")
    group.add_argument("--provider", metavar="MODULE:FUNCTION",
                       help="Your installed function returning a FitProblem for this source")
    parser.add_argument("--threshold", type=float, default=1.)
    parser.add_argument("--curve-points", type=int, default=9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--check-advance", action="store_true",
                        help="Independently verify the center and endpoint angles (RN: adjacent periapses)")
    parser.add_argument("--starts", type=Path, help="JSON list of other optimum vectors for the same data")
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise FileExistsError(f"Choose a new output directory: {args.output}")
        options = dict(threshold=args.threshold, curve_points=args.curve_points, seed=args.seed,
                       check_advance=args.check_advance)
        if args.starts:
            options["starts"] = json.loads(args.starts.read_text(encoding="utf-8-sig"))
        if args.provider:
            module_name, sep, name = args.provider.partition(":")
            if not sep or not name:
                raise ValueError("--provider must be MODULE:FUNCTION")
            factory = getattr(import_module(module_name), name)
            result = profile_fit(factory(args.source), **options)
            result["metadata"]["provider"] = args.provider
        else:
            result = profile_archive(args.source, model=args.model, **options)
        out = write_report(result, args.output)
        print(f"Precession: {math.degrees(result['center']['angle_rad']):.12g} deg per radial period")
        for side in ("lower", "upper"):
            endpoint = result[side]
            width = endpoint.get("error_rad")
            text = "unknown" if width is None else f"{math.degrees(width):.10g} deg"
            print(f"{side}: {text} ({endpoint['status']})")
        coverage = result["coverage"]
        count = coverage["interval_count"]
        print(f"Starting points (including source): {coverage['supplied_start_count']}. "
              f"Explored fit branches: {coverage['explored_branch_count']}. "
              f"Distinct advance intervals on those branches: {count if count is not None else 'undetermined'}.")
        print(f"{result['status']} on explored branches only: {out}")
        return 0 if result["status"] == "complete" else 2
    except (ValueError, OSError, RuntimeError, ImportError, AttributeError) as e:
        print(f"periapsis-profile: {e}", file=sys.stderr)
        return 1
