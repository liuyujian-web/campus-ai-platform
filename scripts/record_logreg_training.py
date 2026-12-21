"""CLI: record fixed training-only softmax objective and gradient history."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.logreg_report import analyze_logreg_training
from ml.reporting import run_report


if __name__ == '__main__':
    raise SystemExit(run_report(analyze_logreg_training, 'Record logistic training states without holdout scoring.'))
