"""Read-only grouped split and train-only feature diagnostics; no model fitting."""
import csv
import hashlib
import json
from pathlib import Path

from ml.quality import check_data
from ml.text_features import prepare_text_features
from ml.text_split import PARTITIONS, describe_text_split, split_text_groups


def analyze_text_split(data_dir='data'):
    quality = check_data(data_dir)
    report = {
        'schema_version': 1, 'ok': quality['ok'], 'status': quality['status'],
        'quality': quality, 'analysis': None,
        'notes': [
            'Diagnostics only: no model is trained and no model score is reported.',
            'Verbatim exact strings are groups, including all conflicting labels and source markers.',
            'Sorted groups, NumPy default_rng(seed=7); train first, then validation, then test.',
            'Ratios target group counts, not row counts: validation/test=max(1,floor(groups*0.2)); train=remainder.',
            'Labels do not influence assignment; no stratification, relabeling, dropping or seed retries.',
            'Only training rows fit vocabulary and IDF; validation/test only transform.',
            'Exact-text isolation does not establish template, semantic, user or time isolation.',
            'Unresolved stored-label conflicts remain; independent annotation is still pending.',
            'Source fingerprint uses rows sorted by text_id, serialized as UTF-8 JSON with '
            'ensure_ascii=False, sort_keys=True, separators=(",", ":").',
        ],
    }
    if not quality['ok']:
        return report
    try:
        with (Path(data_dir) / 'texts.csv').open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream, strict=True))
        partitions = split_text_groups(rows)
        audit = describe_text_split(partitions)
        x_train, x_validation, _, _, vectorizer = prepare_text_features(
            partitions['train'], partitions['validation'])
        matrices = {'train': x_train, 'validation': x_validation,
                    'test': vectorizer.transform([row['text'] for row in partitions['test']])}
        source = json.dumps(sorted(rows, key=lambda row: row['text_id']), ensure_ascii=False,
                            sort_keys=True, separators=(',', ':')).encode('utf-8')
        report['analysis'] = {
            'source_content_sha256': hashlib.sha256(source).hexdigest(),
            'policy': {'kind': 'verbatim_exact_text_groups', 'seed': 7,
                       'validation_group_ratio': 0.2, 'test_group_ratio': 0.2},
            **audit,
            'features': {'ngram_range': [1, 2], 'weighting': 'count', 'min_df': 1,
                         'fit_scope': 'training rows only',
                         'vocabulary_size': len(vectorizer.feature_names_),
                         'partitions': {part: {
                             'shape': list(matrices[part].shape),
                             'coverage': vectorizer.coverage([row['text'] for row in partitions[part]])}
                             for part in PARTITIONS}},
        }
        if any(value['missing_labels'] or value['conflicting_groups']
               for value in audit['partitions'].values()):
            report['status'] = 'warn'
    except (OSError, UnicodeError, csv.Error, KeyError, ValueError) as error:
        report.update(ok=False, status='fail',
                      error=f'Cannot construct grouped split ({type(error).__name__}).')
    return report
