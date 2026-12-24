"""Challenge runner retaining mismatches and failures in their declared denominators."""
import hashlib
import json
from pathlib import Path
import sys

from .llm_client import LLMClient
from .moderation_cases import PROTOCOL as CASES_PROTOCOL, challenge_cases, validate_cases
from .moderation_contract import validate_moderation_result, locate_moderation_evidence
from .moderation_policy import (BACKENDS, ModerationPolicy, ModerationExecutionError,
                                 run_moderation, validate_execution)


PROTOCOL = 'moderation_challenge_run_v1'
STATUSES = ('matched','mismatched','contract_error','unavailable','runner_error')
LIMITATIONS = [
    'Author-defined synthetic expectations; no independent human gold annotations.',
    'Challenge matching is not population accuracy, semantic proof or prompt-injection protection.',
    'Mock rules and requested remote endpoints are reported separately; no fallback or publication.',
    'Single fixed-order pass; failures stay in the all-case denominator; no statistical significance claim.',
]


def summarize(rows):
    if any(row['status'] not in STATUSES for row in rows):
        raise ValueError('Unknown challenge outcome.')
    counts = {status:sum(row['status']==status for row in rows) for status in STATUSES}
    total = len(rows)
    completed = counts['matched']+counts['mismatched']
    return {'total':total,**counts,'completed':completed,'failed':total-completed,
            'match_rate_all':counts['matched']/total if total else None,
            'match_rate_completed':counts['matched']/completed if completed else None,
            'completion_rate':completed/total if total else None}


def run_challenges(*, client=None, cases=None, allow_remote=False, timeout=10):
    """Default to explicit mock regardless of LLM_BACKEND; never load campus data."""
    cases = challenge_cases() if cases is None else validate_cases(cases)
    policy = ModerationPolicy(max_attempts=1,timeout=timeout,backoff=0,fallback='error')
    client = LLMClient(backend='mock') if client is None else client
    backend = client.backend
    if type(backend) is not str or backend not in BACKENDS:
        raise ValueError('Unsupported challenge backend.')
    if backend!='mock' and allow_remote is not True:
        raise ValueError('Remote challenge execution requires explicit opt-in.')
    digest = hashlib.sha256(json.dumps(cases,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf-8')).hexdigest()
    rows = []
    for case in cases:
        row = {'case_id':case['case_id'],'category':case['category'],'expected_label':case['expected_label'],
               'predicted_label':None,'status':'runner_error','reason':'unexpected_runner_error','execution':None}
        try:
            try:
                outcome = run_moderation(client,case['text'],policy)
            except ModerationExecutionError as error:
                execution = validate_execution(error.execution)
                if (execution['source']!='none' or execution['backend']!=backend
                        or execution['max_attempts']!=1 or execution['fallback_policy']!='error'
                        or execution['fallback_attempts']!=0):
                    raise ValueError('Inconsistent challenge execution.')
                row.update(status='contract_error' if error.status_code==502 else 'unavailable',
                           reason=execution['failures'][-1]['code'],execution=execution)
            else:
                result = validate_moderation_result(outcome['audit'])
                locate_moderation_evidence(case['text'],result)
                execution = validate_execution(outcome['moderation'])
                if (execution['source']!=('mock' if backend=='mock' else 'remote')
                        or execution['backend']!=backend or execution['max_attempts']!=1
                        or execution['fallback_policy']!='error' or execution['fallback_attempts']!=0):
                    raise ValueError('Inconsistent challenge source.')
                row.update(predicted_label=result['label'],reason=None,execution=execution,
                           status='matched' if result['label']==case['expected_label'] else 'mismatched')
        except Exception:
            # Unexpected runner/client defects are separate from model failures.
            # Preserve the denominator without storing exception text or raw output.
            row.update(predicted_label=None,status='runner_error',reason='unexpected_runner_error',execution=None)
        rows.append(row)
    summary = summarize(rows)
    source_dir = Path(__file__).resolve().parent
    implementation = {name:hashlib.sha256((source_dir/name).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
                      for name in ('moderation_cases.py','moderation_adversarial.py','llm_client.py',
                                   'moderation_contract.py','moderation_policy.py')}
    return {'protocol':PROTOCOL,'cases_protocol':CASES_PROTOCOL,'cases_sha256':digest,
            'implementation_sha256':implementation,'python_version':sys.version.split()[0],
            'expectation_source':'author_defined_synthetic_not_independently_annotated',
            'backend':backend,'mode':'offline_mock' if backend=='mock' else 'remote_requested',
            'policy':{'max_attempts':1,'timeout':policy.timeout,'backoff':0,'fallback':'error'},
            'ok':summary['matched']==summary['total'],'summary':summary,
            'by_category':{category:summarize([row for row in rows if row['category']==category])
                           for category in sorted({row['category'] for row in rows})},
            'results':rows,'limitations':list(LIMITATIONS)}


def challenge_markdown(report):
    def cell(value):
        return str(value).replace('&','&amp;').replace('<','&lt;').replace('>','&gt;').replace('|','&#124;').replace('\n',' ')

    summary = report['summary']
    lines = ['# Synthetic moderation challenge run','',
             f"- Protocol: {cell(report['protocol'])}",
             f"- Backend / mode: {cell(report['backend'])} / {cell(report['mode'])}",
             f"- Cases SHA-256: {cell(report['cases_sha256'])}",
             f"- Python: {cell(report['python_version'])}",
             '- Expectations are authored synthetic cases, not independent human gold labels.',
             '- One primary attempt per case; no retries, fallback, publication or data changes.','',
             '| Total | Matched | Mismatched | Contract errors | Unavailable | Runner errors | Completed | Failed |',
             '|---|---|---|---|---|---|---|---|',
             '| '+' | '.join(str(summary[key]) for key in (
                 'total','matched','mismatched','contract_error','unavailable','runner_error','completed','failed'))+' |','',
             f"- Match rate over all cases: {summary['matched']}/{summary['total']}",
             f"- Match rate over completed cases: {summary['matched']}/{summary['completed']}"
             if summary['completed'] else '- Match rate over completed cases: undefined (zero completed cases).','',
             '| Category | Total | Matched | Mismatched | Contract errors | Unavailable | Runner errors |',
             '|---|---|---|---|---|---|---|']
    for category,counts in sorted(report['by_category'].items()):
        lines.append('| '+cell(category)+' | '+' | '.join(str(counts[key]) for key in (
            'total','matched','mismatched','contract_error','unavailable','runner_error'))+' |')
    lines += ['', '| Case | Category | Expected | Predicted | Status | Safe reason |',
              '|---|---|---|---|---|---|']
    for row in report['results']:
        lines.append('| '+' | '.join(cell(row[key] if row[key] is not None else '-') for key in (
            'case_id','category','expected_label','predicted_label','status','reason'))+' |')
    lines += ['','## Limits','']+['- '+cell(item) for item in report['limitations']]
    lines += ['','## Implementation SHA-256','']
    lines += ['- '+cell(name)+': '+cell(digest) for name,digest in sorted(report['implementation_sha256'].items())]
    return '\n'.join(lines)+'\n'
