"""CLI: compare four selections from the version-controlled frozen grid."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.classification_comparison import (
    FROZEN_INPUT, analyze_classification_comparison, classification_comparison_markdown,
)
from ml.reporting import run_report


if __name__ == '__main__':
    raise SystemExit(run_report(analyze_classification_comparison,
                                'Compare frozen classifiers without test-set selection.',
                                markdown_renderer=classification_comparison_markdown,
                                protected_inputs=(FROZEN_INPUT,)))
