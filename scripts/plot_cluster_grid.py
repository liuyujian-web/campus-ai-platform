"""Render all recorded K-Means grid traces to PNG/SVG/PDF; never train."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.cluster_plot import plot_cluster_grid
from ml.quality import SCHEMAS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('reports/cluster_grid.json'))
    parser.add_argument('--output', type=Path, default=Path('reports/cluster_grid.png'))
    parser.add_argument('--data-dir', type=Path, default=Path('data'),
                        help='Source data directory protected from chart output.')
    args = parser.parse_args()
    try:
        if args.output.suffix.lower() not in ('.png', '.svg', '.pdf'):
            parser.error('--output must use .png, .svg or .pdf.')
        if args.output.resolve().is_relative_to(args.data_dir.resolve()):
            parser.error('--output must be outside --data-dir.')
        sources = [args.input, *(args.data_dir / f'{table}.csv' for table in SCHEMAS)]
        for source in sources:
            if (args.output.resolve() == source.resolve() or (args.output.exists() and source.exists()
                                                             and args.output.samefile(source))):
                parser.error('--output must not alias an input file.')
        report = json.loads(args.input.read_text(encoding='utf-8'))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        plot_cluster_grid(report, args.output)
    except ImportError:
        parser.error('Plotting requires: python -m pip install -r requirements-plots.txt')
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(f'Cannot plot clustering grid ({type(error).__name__}).')
    print(f'Saved all clustering traces -> {args.output}')


if __name__ == '__main__':
    main()
