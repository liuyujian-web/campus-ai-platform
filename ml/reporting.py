"""Shared command-line handling for read-only experiment reports."""
import argparse
import json
from pathlib import Path
import sys

from ml.quality import SCHEMAS


def run_report(build_report, description, *, markdown_renderer=None, protected_inputs=()):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, help='Optional JSON report outside the data directory.')
    if markdown_renderer is not None:
        parser.add_argument('--markdown-output', type=Path, help='Optional Markdown report outside the data directory.')
    args = parser.parse_args()
    outputs = [path for path in (args.output, getattr(args, 'markdown_output', None)) if path is not None]
    for output in outputs:
        try:
            for source in map(Path, protected_inputs):
                if (output.resolve() == source.resolve()
                        or (output.exists() and source.exists() and output.samefile(source))):
                    parser.error('Report outputs must not overwrite a protected input.')
            if output.resolve().is_relative_to(args.data_dir.resolve()):
                parser.error('--output must be outside --data-dir; source CSVs are read-only.')
            if output.exists():
                for table in SCHEMAS:
                    source = args.data_dir / f'{table}.csv'
                    if source.exists() and output.samefile(source):
                        parser.error('--output must not alias a source CSV.')
        except OSError as error:
            parser.error(f'Cannot validate output path ({type(error).__name__}).')
    if len(outputs) == 2:
        try:
            if (outputs[0].resolve() == outputs[1].resolve()
                    or (all(path.exists() for path in outputs) and outputs[0].samefile(outputs[1]))):
                parser.error('JSON and Markdown outputs must be different files.')
        except OSError as error:
            parser.error(f'Cannot validate output paths ({type(error).__name__}).')
    report = build_report(args.data_dir)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + '\n'
    rendered_outputs = [(args.output, rendered)]
    if markdown_renderer is not None and args.markdown_output is not None:
        rendered_outputs.append((args.markdown_output, markdown_renderer(report)))
    for output, content in rendered_outputs:
        if output is None:
            continue
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(content, encoding='utf-8', newline='')
        except OSError as error:
            parser.error(f'Cannot write report ({type(error).__name__}).')
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stdout.write(rendered)
    return 0 if report['ok'] else 1
