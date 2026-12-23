"""CLI for the live ItemKNN evidence audit; base CSVs only."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from ml.recommendation_explanation_report import analyze_recommendation_explanations, recommendation_explanations_markdown
from ml.reporting import run_report


if __name__=='__main__':
    raise SystemExit(run_report(analyze_recommendation_explanations,'Audit live ItemKNN recommendation evidence.',
                                markdown_renderer=recommendation_explanations_markdown))
