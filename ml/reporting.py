"""Shared command-line handling for read-only experiment reports."""
import argparse
import json
from pathlib import Path
import sys

from ml.quality import SCHEMAS


def run_report(build_report, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, help='Optional JSON report outside the data directory.')
    args = parser.parse_args()
    if args.output is not None:
        try:
            if args.output.resolve().is_relative_to(args.data_dir.resolve()):
                parser.error('--output must be outside --data-dir; source CSVs are read-only.')
            if args.output.exists():
                for table in SCHEMAS:
                    source = args.data_dir / f'{table}.csv'
                    if source.exists() and args.output.samefile(source):
                        parser.error('--output must not alias a source CSV.')
        except OSError as error:
            parser.error(f'Cannot validate output path ({type(error).__name__}).')
    report = build_report(args.data_dir)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + '\n'
    if args.output is not None:
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered, encoding='utf-8', newline='')
        except OSError as error:
            parser.error(f'Cannot write report ({type(error).__name__}).')
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stdout.write(rendered)
    return 0 if report['ok'] else 1
