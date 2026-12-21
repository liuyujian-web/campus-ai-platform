"""CLI: python scripts/analyze_text_split.py --output reports/text_split.json."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.reporting import run_report
from ml.text_split_report import analyze_text_split


if __name__ == '__main__':
    raise SystemExit(run_report(analyze_text_split, 'Audit exact-text grouped train/validation/test splits.'))
