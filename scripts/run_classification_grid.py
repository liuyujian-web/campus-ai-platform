"""CLI: run the fixed feature/model grid on train/validation only."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.classification_grid import analyze_classification_grid, classification_grid_markdown
from ml.reporting import run_report


if __name__ == '__main__':
    raise SystemExit(run_report(analyze_classification_grid, 'Compare 78 fixed candidates without test-set scoring.',
                                markdown_renderer=classification_grid_markdown))
