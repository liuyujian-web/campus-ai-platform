"""Prepare independent annotation tasks or evaluate two completed task files."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.annotation import AnnotationError, evaluate_batch, prepare_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--texts', type=Path, default=Path('data/texts.csv'))
    prepare.add_argument('--out-dir', type=Path, required=True)
    prepare.add_argument('--size', type=int, default=100)
    prepare.add_argument('--seed', type=int, default=20260101)
    evaluate = commands.add_parser('evaluate')
    evaluate.add_argument('--texts', type=Path, default=Path('data/texts.csv'))
    evaluate.add_argument('--manifest', type=Path, required=True)
    evaluate.add_argument('--a', type=Path, required=True)
    evaluate.add_argument('--b', type=Path, required=True)
    evaluate.add_argument('--annotator-a', required=True)
    evaluate.add_argument('--annotator-b', required=True)
    evaluate.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            plan = prepare_batch(args.texts, args.out_dir, args.size, args.seed)
            result = {'ok': True, 'status': 'needs_annotations', 'sample_size': plan['size'],
                      'source_sha256': plan['source_sha256'], 'metrics': None}
        else:
            if args.output is not None:
                # Keep reports separate from the entire source and task directories.
                protected = (args.texts, args.manifest, args.a, args.b)
                output = args.output.resolve()
                for source in protected:
                    if output.is_relative_to(source.resolve().parent):
                        raise AnnotationError('Report must be outside source and annotation directories.')
                    if args.output.exists() and args.output.samefile(source):
                        raise AnnotationError('Report must not alias an input file.')
            result = evaluate_batch(args.texts, args.manifest, args.a, args.b,
                                    args.annotator_a, args.annotator_b)
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)
                                       + '\n', encoding='utf-8', newline='')
    except (AnnotationError, OSError) as error:
        result = {'ok': False, 'status': 'invalid_input', 'error': str(error), 'metrics': None}
    sys.stdout.reconfigure(encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 1 if not result['ok'] else (3 if result['status'] == 'needs_annotations' else 0)


if __name__ == '__main__':
    raise SystemExit(main())
