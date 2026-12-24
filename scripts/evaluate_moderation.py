"""Prepare a declared human reference batch, then run failure-aware model evaluation."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from ml.annotation import AnnotationError
from ml.llm_client import LLMClient
from ml.moderation_evaluation import (prepare_reference,run_evaluation,evaluation_markdown,
                                      validate_reference,EvaluationError)
from ml.moderation_policy import BACKENDS, ModerationPolicy


def _load_dataset(path):
    def pairs(entries):
        value = {}
        for key,item in entries:
            if key in value:
                raise EvaluationError('Duplicate dataset field.')
            value[key]=item
        return value

    def invalid_number(value):
        raise EvaluationError('Invalid dataset number.')

    with path.open('rb') as stream:
        raw = stream.read(2*1024*1024+1)
    if len(raw)>2*1024*1024:
        raise EvaluationError('Dataset exceeds size limit.')
    return validate_reference(json.loads(raw.decode('utf-8'),object_pairs_hook=pairs,parse_constant=invalid_number))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--texts',type=Path,default=ROOT/'data/texts.csv')
    prepare.add_argument('--manifest',type=Path,required=True)
    prepare.add_argument('--a',type=Path,required=True)
    prepare.add_argument('--b',type=Path,required=True)
    prepare.add_argument('--annotator-a',required=True)
    prepare.add_argument('--annotator-b',required=True)
    prepare.add_argument('--adjudication',type=Path)
    prepare.add_argument('--adjudicator')
    run = commands.add_parser('run')
    run.add_argument('--dataset',type=Path,required=True)
    run.add_argument('--backend',choices=BACKENDS,default='mock')
    run.add_argument('--connect',action='store_true',help='Permit sending ALL reference texts to the named non-mock endpoint.')
    run.add_argument('--timeout',type=float,default=10)
    run.add_argument('--model-revision',help='Optional operator-declared revision; only its SHA-256 is reported, not verified.')
    for command in (prepare,run):
        command.add_argument('--output-dir',type=Path,help='Create report.json/report.md in a NEW directory only.')
    args = parser.parse_args(argv)
    if args.command=='run' and args.backend!='mock' and not args.connect:
        parser.error('Non-mock evaluation requires explicit --connect; it sends reference texts to that endpoint.')
    try:
        inputs = [getattr(args,key,None) for key in ('texts','manifest','a','b','adjudication','dataset')]
        if args.output_dir is not None:
            target = args.output_dir.resolve()
            protected = [ROOT/name for name in ('data','app','ml','scripts','tests','.git','.venv','reports/teacher_reference')]
            protected += [path.resolve().parent for path in inputs if path is not None]
            if (args.output_dir.exists() or args.output_dir.is_symlink()
                    or any(target.is_relative_to(path.resolve()) for path in protected)):
                raise EvaluationError('Output directory must be new and outside source/input directories.')
        if args.command=='prepare':
            report = prepare_reference(args.texts,args.manifest,args.a,args.b,args.annotator_a,args.annotator_b,
                                        adjudication_path=args.adjudication,adjudicator=args.adjudicator)
        else:
            ModerationPolicy(max_attempts=1,timeout=args.timeout,backoff=0,fallback='error')
            dataset = _load_dataset(args.dataset)
            report = run_evaluation(dataset,client=LLMClient(backend=args.backend),allow_remote=args.connect,
                                    timeout=args.timeout,model_revision=args.model_revision)
        rendered = json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n'
        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True,exist_ok=False)
            (args.output_dir/'report.json').write_text(rendered,encoding='utf-8',newline='')
            (args.output_dir/'report.md').write_text(evaluation_markdown(report),encoding='utf-8',newline='')
            if args.command=='prepare' and report['dataset'] is not None:
                (args.output_dir/'dataset.json').write_text(json.dumps(report['dataset'],ensure_ascii=False,
                    sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='')
    except (AnnotationError,EvaluationError,OSError,ValueError,TypeError,KeyError,RecursionError):
        report = {'status':'invalid_input','reason':'evaluation_input_or_export_invalid','metrics':None}
        rendered = json.dumps(report,sort_keys=True)+'\n'
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stdout.write(rendered)
    if report['status'] in ('needs_annotations','needs_adjudication'):
        return 3
    return 1 if report['status'] in ('invalid_input','complete_with_failures') else 0


if __name__=='__main__':
    raise SystemExit(main())
