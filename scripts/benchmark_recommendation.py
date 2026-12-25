"""Run a fresh, isolated local recommendation cache comparison (no HTTP/LLM)."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from ml.recommendation_benchmark import run_benchmark, benchmark_markdown


def validate_output(path):
    if path is None:
        return
    target=path.resolve()
    protected=[ROOT/name for name in ('data','app','ml','scripts','tests','docs','.git','.venv','.agents','.codex',
                                      'reports/teacher_reference')]
    if path.exists() or path.is_symlink() or any(target.is_relative_to(p.resolve()) for p in protected):
        raise ValueError('Output must be a new directory outside source directories.')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats',type=int,default=30,help='2–100 paired repetitions per fixed key.')
    parser.add_argument('--warmup-rounds',type=int,default=2,help='1–5 untimed warmup rounds.')
    parser.add_argument('--output-dir',type=Path,help='Write report.json/report.md in a NEW directory only.')
    args=parser.parse_args(argv)
    try:
        validate_output(args.output_dir)
        report=run_benchmark(repeats=args.repeats,warmup_rounds=args.warmup_rounds)
        rendered=json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n'
        if args.output_dir is not None:
            validate_output(args.output_dir)
            args.output_dir.mkdir(parents=True,exist_ok=False)
            (args.output_dir/'report.md').write_text(benchmark_markdown(report),encoding='utf-8',newline='')
            (args.output_dir/'report.json').write_text(rendered,encoding='utf-8',newline='')
    except Exception:
        # Startup/config/IO errors must not fabricate a successful timing summary.
        report={'status':'failed','reason':'benchmark_setup_or_export_failed','summary':None}
        rendered=json.dumps(report,sort_keys=True)+'\n'
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stdout.write(rendered)
    return 0 if report['status']=='complete' else 1


if __name__=='__main__':
    raise SystemExit(main())
