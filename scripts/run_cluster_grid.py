"""CLI: predeclared complete multi-seed K-Means grid."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.cluster_grid import analyze_cluster_grid, cluster_grid_markdown
from ml.reporting import run_report


if __name__ == '__main__':
    raise SystemExit(run_report(analyze_cluster_grid, 'Compare fixed K-Means seeds, k and initialization.',
                                markdown_renderer=cluster_grid_markdown))
