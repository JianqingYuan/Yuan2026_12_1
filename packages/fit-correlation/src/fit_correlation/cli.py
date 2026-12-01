"""Read a residual Jacobian, covariance, or archived B4 fit and export correlations."""
import argparse
import csv
from pathlib import Path
import sys

from . import from_covariance, from_jacobian


def _read_matrix(path, kind):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        header = next(rows, None)
        if not header:
            raise ValueError(f"{path}: missing CSV header")
        names = [cell.strip() for cell in header]
        if kind == "covariance":
            if names.pop(0).lower() not in ("", "parameter"):
                raise ValueError(f"{path}: first covariance header must be 'parameter' or blank")
        if not names or any(not name for name in names) or len(set(names)) != len(names):
            raise ValueError(f"{path}: expected a unique, nonempty name for each parameter")

        values = []
        for row in rows:
            if not row:
                continue
            location = f"{path}, line {rows.line_num}"
            if kind == "covariance":
                if len(values) >= len(names):
                    raise ValueError(f"{location}: too many covariance rows")
                expected = names[len(values)]
                if row.pop(0).strip() != expected:
                    raise ValueError(f"{location}: expected covariance row labelled {expected!r}")
            if len(row) != len(names):
                raise ValueError(f"{location}: expected {len(names)} numeric columns, got {len(row)}")
            try:
                values.append([float(cell) for cell in row])
            except ValueError as exc:
                raise ValueError(f"{location}: expected numeric matrix entries") from exc
    if not values:
        raise ValueError(f"{path}: CSV has no matrix entries")
    if kind == "covariance" and len(values) != len(names):
        raise ValueError(f"{path}: expected {len(names)} covariance rows, got {len(values)}")
    return names, values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="kind", required=True)
    for kind, description in (
        ("jacobian", "CSV of a whitened residual Jacobian, with parameter names in the header"),
        ("covariance", "square parameter covariance CSV with matching column and row names"),
        ("b4", "directory containing an accepted B4 fit (requires the separate B4 package)"),
    ):
        command = commands.add_parser(kind, help=description, description=description)
        command.add_argument("input", type=Path)
        command.add_argument("-o", "--output", type=Path, required=True, help="correlation matrix CSV")
    args = parser.parse_args(argv)
    try:
        if args.input.resolve() == args.output.resolve():
            raise ValueError("the output must be a different path from the input")
        if args.kind == "b4":
            from .b4 import from_b4

            if args.output.resolve() in {(args.input / f).resolve() for f in ("case.json", "decision.json")}:
                raise ValueError("choose a CSV output different from the two B4 input files")
            try:
                result = from_b4(args.input)
            except KeyError as exc:
                raise ValueError(f"{args.input}: B4 archive is missing the field {exc}") from exc
        else:
            names, values = _read_matrix(args.input, args.kind)
            calculate = from_jacobian if args.kind == "jacobian" else from_covariance
            result = calculate(values, names=names)
        result.write_csv(args.output)
    except (OSError, ValueError, ImportError, csv.Error) as exc:
        print(f"fit-correlation: {exc}", file=sys.stderr)
        return 2
    return 0
