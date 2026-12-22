"""CLI for deterministic empty-cluster recovery diagnostics."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.cluster_empty_report import analyze_cluster_empty, cluster_empty_markdown
from ml.reporting import run_report


if __name__ == '__main__':
    raise SystemExit(run_report(analyze_cluster_empty, 'Diagnose K-Means empty-cluster recovery.',
                                markdown_renderer=cluster_empty_markdown))
