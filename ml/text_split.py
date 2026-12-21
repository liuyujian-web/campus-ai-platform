"""Deterministic, label-independent exact-text grouping for three-way evaluation."""
from collections import Counter, defaultdict
from itertools import combinations
import math
from numbers import Real

import numpy as np

from ml.text_features import LABELS


PARTITIONS = ('train', 'validation', 'test')


def split_text_groups(rows, *, validation_ratio=0.2, test_ratio=0.2, seed=7):
    """Split distinct verbatim strings, retaining every row and conflicting label.

    Ratios target group counts, not row counts. Sort strings before seeded
    permutation and IDs within partitions, making CSV row order irrelevant.
    No labels, source markers, scores or retry logic influence assignment.
    """
    for ratio in (validation_ratio, test_ratio):
        if (isinstance(ratio, bool) or not isinstance(ratio, Real)
                or not math.isfinite(ratio) or not 0 < ratio < 1):
            raise ValueError('Ratios must be finite numbers strictly between zero and one.')
    if validation_ratio + test_ratio >= 1:
        raise ValueError('Validation and test ratios must leave training groups.')
    if type(seed) is not int or seed < 0:
        raise ValueError('seed must be a nonnegative integer.')
    groups, seen = defaultdict(list), set()
    for row in rows:
        if (not isinstance(row, dict)
                or any(key not in row for key in ('text_id', 'text', 'label'))
                or not isinstance(row['text_id'], str) or not row['text_id']
                or not isinstance(row['text'], str) or not row['text']
                or not isinstance(row['label'], str) or row['label'] not in LABELS):
            raise ValueError('Rows require nonempty string text_id/text and a known task label.')
        if row['text_id'] in seen:
            raise ValueError('text_id must be unique.')
        seen.add(row['text_id'])
        groups[row['text']].append(row)
    names = sorted(groups)
    if len(names) < 3:
        raise ValueError('At least three distinct texts are required.')
    n_validation = max(1, int(len(names) * validation_ratio))
    n_test = max(1, int(len(names) * test_ratio))
    n_train = len(names) - n_validation - n_test
    if n_train < 1:
        raise ValueError('Ratios leave no training group.')
    order = np.random.default_rng(seed).permutation(len(names))
    indices = (order[:n_train], order[n_train:n_train + n_validation],
               order[n_train + n_validation:])
    return {part: sorted((row for index in selected for row in groups[names[index]]),
                         key=lambda row: row['text_id'])
            for part, selected in zip(PARTITIONS, indices)}


def describe_text_split(partitions):
    """Audit assignments without emitting text bodies or resolving label conflicts."""
    texts = {part: {row['text'] for row in partitions[part]} for part in PARTITIONS}
    result = {'partitions': {}, 'shared_exact_texts': {}}
    for part in PARTITIONS:
        rows = partitions[part]
        counts = Counter(row['label'] for row in rows)
        groups = defaultdict(set)
        for row in rows:
            groups[row['text']].add(row['label'])
        result['partitions'][part] = {
            'rows': len(rows), 'groups': len(texts[part]),
            'text_ids': [row['text_id'] for row in rows],
            'label_counts': {label: counts[label] for label in LABELS},
            'missing_labels': [label for label in LABELS if not counts[label]],
            'conflicting_groups': sum(len(labels) > 1 for labels in groups.values()),
        }
    for left, right in combinations(PARTITIONS, 2):
        result['shared_exact_texts'][f'{left}/{right}'] = len(texts[left] & texts[right])
    return result
