"""CLI: fixed recommender hyperparameters selected on validation only."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.recommendation_grid import analyze_recommendation_grid, recommendation_grid_markdown
from ml.reporting import run_report


if __name__ == '__main__':
    raise SystemExit(run_report(analyze_recommendation_grid, 'Run fixed recommendation validation grid.',
                                markdown_renderer=recommendation_grid_markdown))
