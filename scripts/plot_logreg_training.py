"""Render saved training JSON as a standalone PNG/SVG/PDF without fitting."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.quality import SCHEMAS
from ml.training_plot import plot_training_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('reports/logreg_training.json'))
    parser.add_argument('--output', type=Path, default=Path('reports/logreg_training.png'))
    parser.add_argument('--data-dir', type=Path, default=Path('data'),
                        help='Source data directory to protect from chart output.')
    args = parser.parse_args()
    try:
        if args.output.suffix.lower() not in ('.png', '.svg', '.pdf'):
            parser.error('--output must use .png, .svg or .pdf.')
        if args.output.resolve().is_relative_to(args.data_dir.resolve()):
            parser.error('--output must be outside --data-dir.')
        sources = [args.input, *(args.data_dir / f'{table}.csv' for table in SCHEMAS)]
        if args.output.exists() and any(path.exists() and args.output.samefile(path) for path in sources):
            parser.error('--output must not alias an input file.')
        report = json.loads(args.input.read_text(encoding='utf-8'))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        plot_training_report(report, args.output)
    except ImportError:
        parser.error('Plotting requires: python -m pip install -r requirements-plots.txt')
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(f'Cannot plot training report ({type(error).__name__}).')
    print(f'Saved training curve -> {args.output}')


if __name__ == '__main__':
    main()
