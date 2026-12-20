"""CLI: python scripts/analyze_noise.py --output reports/noise.json."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.noise import analyze_noise
from ml.reporting import run_report


if __name__ == '__main__':
    raise SystemExit(run_report(analyze_noise, 'Analyze observed noise markers without changing CSVs.'))
