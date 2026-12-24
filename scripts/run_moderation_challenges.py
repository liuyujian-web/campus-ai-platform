"""Run fixed synthetic moderation challenges; default mock, explicit remote opt-in."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from ml.llm_client import LLMClient
from ml.moderation_adversarial import run_challenges, challenge_markdown
from ml.moderation_policy import BACKENDS, ModerationPolicy


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=BACKENDS,default='mock')
    parser.add_argument('--connect',action='store_true',help='Permit the named non-mock backend; 24 synthetic requests may incur charges.')
    parser.add_argument('--timeout',type=float,default=10,help='Per-call socket timeout, >0 and <=30; not a total deadline.')
    parser.add_argument('--output-dir',type=Path,help='New directory for report.json/report.md; existing paths are never reused.')
    args = parser.parse_args(argv)
    if args.backend!='mock' and not args.connect:
        parser.error('Non-mock challenges require explicit --connect.')
    try:
        ModerationPolicy(max_attempts=1,timeout=args.timeout,backoff=0,fallback='error')
        if args.output_dir is not None:
            target = args.output_dir.resolve()
            protected = [ROOT/name for name in ('data','app','ml','scripts','tests','.git','.venv','reports/teacher_reference')]
            if args.output_dir.exists() or args.output_dir.is_symlink() or any(target.is_relative_to(path.resolve()) for path in protected):
                parser.error('Report directory must be new and outside protected source directories.')
    except (ValueError,OSError):
        parser.error('Invalid timeout or report directory.')
    report = run_challenges(client=LLMClient(backend=args.backend),allow_remote=args.connect,timeout=args.timeout)
    rendered = json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n'
    if args.output_dir is not None:
        try:
            # Do not reuse a directory even if it appeared after the preflight.
            args.output_dir.mkdir(parents=True,exist_ok=False)
            (args.output_dir/'report.json').write_text(rendered,encoding='utf-8',newline='')
            (args.output_dir/'report.md').write_text(challenge_markdown(report),encoding='utf-8',newline='')
        except OSError:
            parser.error('Could not create the new report directory; no existing reports were overwritten.')
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stdout.write(rendered)
    return 0 if report['ok'] else 1


if __name__=='__main__':
    raise SystemExit(main())
