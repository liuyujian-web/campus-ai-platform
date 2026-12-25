"""Inspect, back up, or restore online posts; restoration always uses a new path."""
import argparse
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.publication_backup import BackupError, copy_database, inspect_database


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    for name in ('inspect', 'backup', 'restore'):
        command = commands.add_parser(name)
        command.add_argument('--source', type=Path, required=True,
                             help='Existing current-schema database; never created or migrated.')
        if name != 'inspect':
            command.add_argument('--output', type=Path, required=True,
                                 help='NEW .sqlite3 path inside project runtime/. No overwrite mode.')
    args = parser.parse_args(argv)
    try:
        result = (inspect_database(args.source) if args.operation == 'inspect' else
                  copy_database(args.source, args.output, operation=args.operation))
    except (BackupError, sqlite3.Error, OSError, OverflowError):
        result = {'status': 'failed', 'reason': 'publication_copy_input_or_verification_failed',
                  'operation': args.operation, 'existing_files_overwritten': False,
                  'note': 'A newly created incomplete output may remain; do not reuse that path.'}
        code = 1
    else:
        code = 0
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
