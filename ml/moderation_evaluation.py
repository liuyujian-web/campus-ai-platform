"""Declared human reference preparation and failure-aware moderation metrics."""
import hashlib
import json
from pathlib import Path
import re
import sys

from .annotation import evaluate_batch, make_plan, _labels, _read
from .llm_client import LLMClient
from .moderation_adversarial import run_challenges, STATUSES
from .moderation_cases import LABELS
from .moderation_contract import validate_moderation_text


DATASET_PROTOCOL = 'declared_moderation_reference_v1'
REPORT_PROTOCOL = 'moderation_evaluation_v1'
BASIS = 'declared_two_rater_consensus_with_optional_adjudication'
NOTES = [
    'Human identities, independence and adjudication are declarations, not software-verified facts.',
    'Existing stored labels are not reference labels; no partial reference metrics are produced.',
    'The sample represents unique source templates, not source-row frequency or a new final holdout.',
    'All-case classification counts failures as missing predictions; completed-case metrics are conditional.',
    'No semantic evidence assessment, confidence calibration, significance test or production safety claim.',
]


class EvaluationError(ValueError):
    """Fixed diagnostic text, without source contents or backend configuration."""


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def _sha(payload):
    return hashlib.sha256(payload).hexdigest()


def _is_sha(value):
    return type(value) is str and re.fullmatch('[a-f0-9]{64}',value) is not None


def prepare_reference(texts_path,manifest_path,a_path,b_path,annotator_a,annotator_b,
                      *,adjudication_path=None,adjudicator=None):
    """Recheck existing blind tasks; never copy old source labels as references."""
    agreement = evaluate_batch(texts_path,manifest_path,a_path,b_path,annotator_a,annotator_b)
    result = {'protocol':DATASET_PROTOCOL,'status':'needs_annotations','sample_size':agreement['sample_size'],
              'coverage':agreement['coverage'],'disagreements':None,'unresolved':None,
              'source_sha256':agreement['source_sha256'],'manifest_sha256':agreement['manifest_sha256'],
              'annotation_sha256':agreement['annotation_sha256'],'dataset':None,'metrics':None,'notes':list(NOTES)}
    if agreement['status']!='complete':
        return result
    manifest_bytes = _read(manifest_path)
    a_bytes,b_bytes = _read(a_path),_read(b_path)
    if (_sha(manifest_bytes)!=agreement['manifest_sha256'] or _sha(a_bytes)!=agreement['annotation_sha256']['a']
            or _sha(b_bytes)!=agreement['annotation_sha256']['b']):
        raise EvaluationError('Reference inputs changed during preparation.')
    manifest = json.loads(manifest_bytes.decode('utf-8'))
    plan,tasks = make_plan(texts_path,manifest['size'],manifest['seed'])
    if plan!=manifest:
        raise EvaluationError('Reference source or manifest changed.')
    a,b = _labels(a_bytes,tasks),_labels(b_bytes,tasks)
    disagreements = {key for key in a if a[key]!=b[key]}
    result.update(status='needs_adjudication',disagreements=len(disagreements),unresolved=len(disagreements))
    adjudicated = {}
    adjudication_sha = None
    if adjudication_path is not None:
        if type(adjudicator) is not str or not adjudicator.strip():
            raise EvaluationError('An adjudicator declaration is required.')
        for other in (a_path,b_path):
            if Path(adjudication_path).samefile(other):
                raise EvaluationError('Adjudication must be a separate file.')
        payload = _read(adjudication_path)
        adjudicated = _labels(payload,tasks)
        if any(adjudicated[key] for key in a if key not in disagreements):
            raise EvaluationError('Adjudication may label disagreements only.')
        adjudication_sha = _sha(payload)
    unresolved = sum(not adjudicated.get(key) for key in disagreements)
    result['unresolved']=unresolved
    if unresolved:
        return result
    samples = [{'sample_id':f'sample_{i:04d}','text_id':task['text_id'],'text':task['text'],
                'text_sha256':task['text_sha256'],
                'reference_label':adjudicated[task['text_id']] if task['text_id'] in disagreements else a[task['text_id']]}
               for i,task in enumerate(tasks,1)]
    body = {'protocol':DATASET_PROTOCOL,'label_basis':BASIS,'source_sha256':plan['source_sha256'],
            'manifest_sha256':agreement['manifest_sha256'],'annotation_sha256':agreement['annotation_sha256'],
            'adjudication_sha256':adjudication_sha,'adjudicated_count':len(disagreements),'samples':samples}
    dataset = {**body,'dataset_sha256':fingerprint(body)}
    validate_reference(dataset)
    result.update(status='ready',dataset=dataset)
    return result


def validate_reference(dataset):
    fields = {'protocol','label_basis','source_sha256','manifest_sha256','annotation_sha256',
              'adjudication_sha256','adjudicated_count','samples','dataset_sha256'}
    if type(dataset) is not dict or set(dataset)!=fields:
        raise EvaluationError('Invalid reference dataset fields.')
    if dataset['protocol']!=DATASET_PROTOCOL or dataset['label_basis']!=BASIS:
        raise EvaluationError('Invalid reference protocol or label basis.')
    for key in ('source_sha256','manifest_sha256','dataset_sha256'):
        if not _is_sha(dataset[key]):
            raise EvaluationError('Invalid reference fingerprint.')
    annotations = dataset['annotation_sha256']
    if type(annotations) is not dict or set(annotations)!={'a','b'} or not all(_is_sha(v) for v in annotations.values()):
        raise EvaluationError('Invalid annotation fingerprints.')
    samples = dataset['samples']
    count = dataset['adjudicated_count']
    if (type(samples) is not list or not 1<=len(samples)<=100 or type(count) is not int
            or not 0<=count<=len(samples) or (count>0 and not _is_sha(dataset['adjudication_sha256']))
            or (dataset['adjudication_sha256'] is not None and not _is_sha(dataset['adjudication_sha256']))):
        raise EvaluationError('Invalid reference coverage or adjudication.')
    ids,texts = set(),set()
    for i,sample in enumerate(samples,1):
        if (type(sample) is not dict or set(sample)!={'sample_id','text_id','text','text_sha256','reference_label'}
                or sample['sample_id']!=f'sample_{i:04d}' or type(sample['text_id']) is not str
                or not sample['text_id'].strip() or sample['text_id'] in ids
                or type(sample['reference_label']) is not str or sample['reference_label'] not in LABELS):
            raise EvaluationError('Invalid reference sample.')
        validate_moderation_text(sample['text'])
        if sample['text'] in texts or sample['text_sha256']!=_sha(sample['text'].encode('utf-8')):
            raise EvaluationError('Duplicate text or changed sample fingerprint.')
        ids.add(sample['text_id'])
        texts.add(sample['text'])
    if dataset['dataset_sha256']!=fingerprint({k:v for k,v in dataset.items() if k!='dataset_sha256'}):
        raise EvaluationError('Reference dataset fingerprint mismatch.')
    return dataset


def classification_metrics(references,predictions):
    """Four fixed labels; a fifth prediction column retains unavailable outputs."""
    if len(references)!=len(predictions):
        raise EvaluationError('Metric inputs must align.')
    if any(type(v) is not str or v not in LABELS for v in references):
        raise EvaluationError('Invalid reference metric label.')
    if any(v is not None and (type(v) is not str or v not in LABELS) for v in predictions):
        raise EvaluationError('Invalid prediction metric label.')
    matrix = [[0]*5 for _ in LABELS]
    for reference,prediction in zip(references,predictions):
        matrix[LABELS.index(reference)][4 if prediction is None else LABELS.index(prediction)]+=1
    per_class = {}
    for i,label in enumerate(LABELS):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        precision = tp/predicted if predicted else 0.
        recall = tp/support if support else 0.
        f1 = 2*tp/(support+predicted) if support+predicted else 0.
        per_class[label]={'support':support,'predicted':predicted,'true_positive':tp,
                          'precision':precision,'recall':recall,'f1':f1}
    total = len(references)
    return {'labels':list(LABELS),'matrix_rows':'reference','matrix_columns':[*LABELS,'no_valid_result'],
            'confusion_matrix':matrix,'total':total,'correct':sum(matrix[i][i] for i in range(4)),
            'accuracy':sum(matrix[i][i] for i in range(4))/total if total else None,
            'macro_f1':sum(row['f1'] for row in per_class.values())/4 if total else None,
            'per_class':per_class,'zero_division':0,'macro_labels':'all_four_fixed_labels'}


def evaluate_results(dataset,rows):
    validate_reference(dataset)
    samples = dataset['samples']
    if type(rows) is not list or len(rows)!=len(samples):
        raise EvaluationError('Evaluation results must cover every sample exactly once in order.')
    references,predictions = [],[]
    counts = {status:0 for status in STATUSES}
    for sample,row in zip(samples,rows):
        if (type(row) is not dict or row.get('case_id')!=sample['sample_id']
                or row.get('expected_label')!=sample['reference_label'] or row.get('status') not in STATUSES):
            raise EvaluationError('Result identity or reference mismatch.')
        prediction = row.get('predicted_label')
        status = row['status']
        if status in ('matched','mismatched'):
            if (type(prediction) is not str or prediction not in LABELS
                    or (status=='matched')!=(prediction==sample['reference_label'])):
                raise EvaluationError('Inconsistent valid prediction.')
        elif prediction is not None:
            raise EvaluationError('Failed results cannot provide predictions.')
        counts[status]+=1
        references.append(sample['reference_label'])
        predictions.append(prediction)
    complete = [(a,b) for a,b in zip(references,predictions) if b is not None]
    normal = references.count('normal')
    violating = len(references)-normal
    false_allow = sum(a!='normal' and b=='normal' for a,b in zip(references,predictions))
    false_block = sum(a=='normal' and b is not None and b!='normal' for a,b in zip(references,predictions))
    return {'outcomes':counts,'total':len(samples),'completed':len(complete),'failed':len(samples)-len(complete),
            'completion_rate':len(complete)/len(samples),
            'all_cases':classification_metrics(references,predictions),
            'completed_cases':classification_metrics([a for a,b in complete],[b for a,b in complete]),
            'binary_reference':{'normal':normal,'violating':violating,'false_allow':false_allow,'false_block':false_block,
                'false_allow_over_all_violating':false_allow/violating if violating else None,
                'false_block_over_all_normal':false_block/normal if normal else None,
                'unresolved_normal':sum(a=='normal' and b is None for a,b in zip(references,predictions)),
                'unresolved_violating':sum(a!='normal' and b is None for a,b in zip(references,predictions))}}


def run_evaluation(dataset,*,client=None,allow_remote=False,timeout=10,model_revision=None):
    validate_reference(dataset)
    revision_sha = None
    if model_revision is not None:
        if type(model_revision) is not str or not model_revision.strip() or len(model_revision)>256:
            raise EvaluationError('Invalid model revision declaration.')
        try:
            revision_sha = _sha(model_revision.encode('utf-8'))
        except UnicodeError:
            raise EvaluationError('Invalid model revision declaration.') from None
    client = LLMClient(backend='mock') if client is None else client
    model = getattr(client,'model',None)
    try:
        model_sha = _sha(model.encode('utf-8')) if client.backend!='mock' and type(model) is str else None
    except UnicodeError:
        # Invalid backend config will be counted by the existing client; do not
        # lose its per-sample failures while trying to describe the config.
        model_sha = None
    cases = [{'case_id':sample['sample_id'],'category':'reference_batch','text':sample['text'],
              'expected_label':sample['reference_label'],'note':'Declared human reference batch.'}
             for sample in dataset['samples']]
    # Reuse only fixed single-attempt execution, not synthetic expectation metadata.
    execution = run_challenges(client=client,cases=cases,allow_remote=allow_remote,timeout=timeout)
    metrics = evaluate_results(dataset,execution['results'])
    return {'protocol':REPORT_PROTOCOL,'status':'complete_with_failures' if metrics['failed'] else 'complete',
            'dataset_sha256':dataset['dataset_sha256'],'source_sha256':dataset['source_sha256'],
            'label_basis':dataset['label_basis'],'annotation_sha256':dataset['annotation_sha256'],
            'manifest_sha256':dataset['manifest_sha256'],'adjudication_sha256':dataset['adjudication_sha256'],
            'backend':client.backend,'mode':'offline_mock' if client.backend=='mock' else 'remote_requested',
            'model_id_sha256':model_sha,'declared_revision_sha256':revision_sha,
            'revision_verified':False,'policy':execution['policy'],'python_version':sys.version.split()[0],
            'implementation_sha256':{**execution['implementation_sha256'],
                **{name:_sha((Path(__file__).parent/name).read_text(encoding='utf-8').encode('utf-8'))
                   for name in ('moderation_evaluation.py','annotation.py')}},
            'metrics':metrics,'results':execution['results'],'notes':list(NOTES)}


def evaluation_markdown(report):
    if report.get('protocol')==DATASET_PROTOCOL:
        return ('# Moderation reference preparation\n\n'
                f"- Status: {report['status']}\n- Sample size: {report['sample_size']}\n"
                f"- Paired annotations: {report['coverage']['paired']}\n"
                '- Metrics: not produced during reference preparation.\n'
                '- Pending labels and unresolved disagreements block reference export.\n'
                '- Independence and adjudication are declarations, not verified facts.\n')
    metrics = report['metrics']
    lines = ['# Moderation model evaluation','',
             f"- Status: {report['status']}",f"- Backend / mode: {report['backend']} / {report['mode']}",
             f"- Dataset SHA-256: {report['dataset_sha256']}",
             f"- Total / completed / failed: {metrics['total']} / {metrics['completed']} / {metrics['failed']}",
             '- Label provenance and model revision are declared, not independently verified.','',
             '| Metric | All cases | Completed cases |','|---|---|---|']
    for name in ('accuracy','macro_f1'):
        lines.append(f"| {name} | {metrics['all_cases'][name]} | {metrics['completed_cases'][name]} |")
    lines += ['','## All-case confusion matrix','',
              '| Reference | normal | ad | abuse | privacy | no_valid_result |',
              '|---|---|---|---|---|---|']
    for label,row in zip(LABELS,metrics['all_cases']['confusion_matrix']):
        lines.append('| '+label+' | '+' | '.join(map(str,row))+' |')
    lines += ['','## Binary reference counts','']
    lines += ['- '+key+': '+str(value) for key,value in sorted(metrics['binary_reference'].items())]
    lines += ['','## Limits','']+['- '+note for note in report['notes']]
    return '\n'.join(lines)+'\n'
