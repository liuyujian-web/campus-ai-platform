"""CLI: fixed social/graph/weight/L2 ablations of the frozen SocialMF."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from ml.recommendation_ablation import FROZEN_INPUT, analyze_recommendation_ablation, recommendation_ablation_markdown
from ml.reporting import run_report


if __name__=='__main__':
    raise SystemExit(run_report(analyze_recommendation_ablation, 'Ablate frozen SocialMF without reselection.',
                                markdown_renderer=recommendation_ablation_markdown,
                                protected_inputs=(FROZEN_INPUT,)))
