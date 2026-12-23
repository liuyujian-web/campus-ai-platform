"""CLI: train-only SocialMF formula and alpha-zero diagnostic."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.reporting import run_report
from ml.social_mf_report import analyze_social_mf, social_mf_markdown


if __name__ == '__main__':
    raise SystemExit(run_report(analyze_social_mf, 'Verify SocialMF without held-out scoring.',
                                markdown_renderer=social_mf_markdown))
