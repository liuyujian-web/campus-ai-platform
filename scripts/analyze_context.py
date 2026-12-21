"""CLI: python scripts/analyze_context.py --output reports/context.json."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.context import analyze_context
from ml.reporting import run_report


if __name__ == '__main__':
    raise SystemExit(run_report(analyze_context, 'Validate and describe calendar context features.'))
