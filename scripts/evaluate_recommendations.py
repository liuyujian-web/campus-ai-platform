"""CLI: fixed four-model ranking and simulated cold-user evaluation."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.recommendation_report import analyze_recommendations, recommendation_markdown
from ml.reporting import run_report


if __name__ == '__main__':
    raise SystemExit(run_report(analyze_recommendations, 'Evaluate fixed recommenders and cold cohorts.',
                                markdown_renderer=recommendation_markdown))
