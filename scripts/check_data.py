'''CLI: python scripts/check_data.py --data-dir data --output reports/data_quality.json.'''
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.quality import check_data
from ml.reporting import run_report


def main():
    return run_report(check_data, 'Check experiment CSVs without modifying them.')


if __name__ == '__main__':
    raise SystemExit(main())
