"""Legacy random-row feature diagnostics, without training or model scores."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from ml.data import train_test_split
from ml.quality import check_data
from ml.text_features import LABELS, prepare_text_features


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def analyze_text_features(data_dir='data'):
    quality = check_data(data_dir)
    report = {
        'schema_version': 1, 'ok': quality['ok'], 'status': quality['status'],
        'quality': quality, 'analysis': None,
        'notes': [
            'Feature diagnostics only: no classifier is trained and no accuracy/F1 is reported.',
            'Existing supervised model reports remain historical baseline results until explicitly regenerated.',
            'Legacy diagnostic retains random row split test_ratio=0.25, seed=7; current grouped splits are audited by analyze_text_split.py.',
            'Train-only vocabulary/IDF does not remove duplicate-text leakage or test-based hyperparameter selection.',
            'Text strings are preserved verbatim; labels/source/IDs are excluded from feature extraction.',
            'Fingerprints use parsed content or ordered names serialized as UTF-8 JSON '
            'with ensure_ascii=False, sort_keys=True, separators=(",", ":").',
            'Matrices are dense float32; increasing vocabulary or sample size increases memory use.',
        ],
    }
    if not quality['ok']:
        return report
    try:
        with (Path(data_dir) / 'texts.csv').open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream, strict=True))
        train, test = train_test_split(rows, 0.25, seed=7)
        train_text, test_text = [row['text'] for row in train], [row['text'] for row in test]
        variants = []
        for mode in ('count', 'binary', 'tfidf'):
            x_train, x_test, _, _, vectorizer = prepare_text_features(train, test, weighting=mode)

            def summary(matrix, documents):
                nonzero = int(np.count_nonzero(matrix))
                return {'shape': list(matrix.shape), 'dtype': str(matrix.dtype),
                        'nonzero': nonzero, 'density': nonzero / matrix.size if matrix.size else None,
                        'dense_bytes': matrix.nbytes, 'coverage': vectorizer.coverage(documents)}

            variants.append({
                'weighting': mode, 'ngram_range': list(vectorizer.ngram_range),
                'min_df': vectorizer.min_df, 'fit_scope': 'training rows only',
                'vocabulary_size': len(vectorizer.feature_names_),
                'unigrams': sum(len(term) == 1 for term in vectorizer.feature_names_),
                'bigrams': sum(len(term) == 2 for term in vectorizer.feature_names_),
                'vocabulary_sha256': _fingerprint(vectorizer.feature_names_),
                'idf_sha256': _fingerprint(vectorizer.idf_.tolist()),
                'train': summary(x_train, train_text), 'test': summary(x_test, test_text),
            })
    except (OSError, UnicodeError, csv.Error, KeyError, ValueError) as error:
        report.update(ok=False, status='fail',
                      error=f'Cannot build text features ({type(error).__name__}).')
        return report
    overlap = set(train_text) & set(test_text)
    if overlap:
        report['status'] = 'warn'
    report['analysis'] = {
        'source_content_sha256': _fingerprint(rows), 'labels': list(LABELS),
        'split': {'kind': 'random_rows', 'seed': 7, 'test_ratio': 0.25,
                  'train_rows': len(train), 'test_rows': len(test),
                  'train_ids_sha256': _fingerprint([row['text_id'] for row in train]),
                  'test_ids_sha256': _fingerprint([row['text_id'] for row in test]),
                  'shared_exact_texts': len(overlap),
                  'test_rows_with_text_seen_in_train': sum(text in overlap for text in test_text)},
        'variants': variants,
    }
    return report
