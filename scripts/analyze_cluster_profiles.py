"""CLI: describe the existing, frozen representative clustering run."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.cluster_profiles import FROZEN_INPUT, analyze_cluster_profiles, cluster_profiles_markdown
from ml.reporting import run_report


if __name__ == '__main__':
    raise SystemExit(run_report(analyze_cluster_profiles, 'Explain the frozen clustering representative.',
                                markdown_renderer=cluster_profiles_markdown,
                                protected_inputs=(FROZEN_INPUT,)))
