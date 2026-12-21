"""CLI: python scripts/analyze_text_features.py --output reports/text_features.json."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.reporting import run_report
from ml.text_feature_report import analyze_text_features


if __name__ == '__main__':
    raise SystemExit(run_report(analyze_text_features, 'Describe train-fitted text features without scoring models.'))
