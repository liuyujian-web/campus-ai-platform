"""CLI: read-only K-Means random/K-Means++ initialization diagnostic."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.cluster_initialization import analyze_cluster_initialization, cluster_initialization_markdown
from ml.reporting import run_report


if __name__ == '__main__':
    raise SystemExit(run_report(analyze_cluster_initialization, 'Diagnose fixed-seed K-Means initialization.',
                                markdown_renderer=cluster_initialization_markdown))
