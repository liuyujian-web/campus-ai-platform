"""CLI: python scripts/analyze_logreg.py --output reports/logreg_optimizer.json."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.logreg_report import analyze_logreg_optimizer
from ml.reporting import run_report


if __name__ == '__main__':
    raise SystemExit(run_report(analyze_logreg_optimizer, 'Check corrected softmax optimization on training rows only.'))
