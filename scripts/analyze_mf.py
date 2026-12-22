"""CLI: deterministic MF optimizer diagnostic on training interactions only."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.mf_report import analyze_mf_optimizer, mf_optimizer_markdown
from ml.reporting import run_report


if __name__ == '__main__':
    raise SystemExit(run_report(analyze_mf_optimizer, 'Verify MF training updates without holdout scoring.',
                                markdown_renderer=mf_optimizer_markdown))
