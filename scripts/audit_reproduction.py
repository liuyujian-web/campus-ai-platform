"""Inventory by default; --run-tests explicitly runs the fixed offline regression checks."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.reproduction_audit import run_audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='NEW direct child of the project runtime/ or reports/. Never reused.')
    parser.add_argument('--run-tests', action='store_true', help='Run all Python tests, 3 Node checks and data comparison; may take >10 minutes.')
    args = parser.parse_args(argv)
    try:
        report = run_audit(args.output_dir, run_tests=args.run_tests,
                           progress=lambda name: print('Running ' + name, file=sys.stderr, flush=True))
    except (OSError, ValueError):
        print('Audit could not read inputs or create a new output directory.', file=sys.stderr)
        return 2
    print(f"Audit status: {report['status']}; checks {report['check_summary']['passed']}/{report['check_summary']['planned']}; "
          f"inputs unchanged: {report['inputs_unchanged']}")
    return 1 if report['status'] == 'failed' else 0


if __name__ == '__main__':
    raise SystemExit(main())
