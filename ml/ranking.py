"""Binary full-catalog ranking evaluation with explicit cohorts/denominators."""
import numpy as np


RANKING_PROTOCOL = 'binary_full_catalog_fixed_k_eligible_users_stable_ties_v1'


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f'{name} must be a positive integer.')


def _inputs(training, heldout, scores, k, cold_threshold):
    _positive_integer(k, 'k')
    _positive_integer(cold_threshold, 'cold_threshold')
    training, heldout, scores = map(np.asarray, (training, heldout, scores))
    if (training.ndim != 2 or min(training.shape) == 0
            or heldout.shape != training.shape or scores.shape != training.shape):
        raise ValueError('Training, heldout and scores must be aligned nonempty matrices.')
    for values in (training, heldout):
        if (values.dtype.kind not in 'biuf' or not np.isfinite(values).all()
                or not ((values == 0) | (values == 1)).all()):
            raise ValueError('Training/heldout must be finite binary matrices.')
    if np.any((training > 0) & (heldout > 0)):
        raise ValueError('Training and heldout positive pairs must be disjoint.')
    if scores.dtype.kind not in 'iuf' or not np.isfinite(scores).all():
        raise ValueError('Scores must be finite real numeric values, including masked entries.')
    return training, heldout, scores


def _summary(rows, k):
    eligible = [row for row in rows if row['eligible']]
    n = len(eligible)
    hits = sum(row['hits'] for row in eligible)
    positives = sum(row['heldout_positives'] for row in eligible)
    return {
        'users': len(rows), 'eligible_users': n, 'excluded_no_holdout': len(rows)-n,
        'hits': hits, 'heldout_positives': positives, 'fixed_slots': n*k,
        'returned_slots': sum(len(row['top_indices']) for row in eligible),
        'short_lists': sum(len(row['top_indices']) < k for row in eligible),
        'precision_at_k': hits/(n*k) if n else None,
        'precision_available_macro': sum(row['precision_available'] for row in eligible)/n if n else None,
        'recall_macro': sum(row['recall'] for row in eligible)/n if n else None,
        'recall_micro': hits/positives if positives else None,
        'hit_rate': sum(row['hits'] > 0 for row in eligible)/n if n else None,
    }


def evaluate_ranking(training, heldout, scores, k=10, *, cold_threshold=3):
    """Rank all unobserved items, never sample negatives or inspect labels to rank.

    Ties use ascending column index (canonical item order). Primary P@K divides
    by requested K, even for short lists; available precision is separate.
    Only users with heldout positives enter metric means. Empty cohorts return
    None, not fake zero. Train-degree cohorts include every user for auditing.
    """
    training, heldout, scores = _inputs(training, heldout, scores, k, cold_threshold)
    k, cold_threshold = int(k), int(cold_threshold)
    rows = []
    for i in range(len(training)):
        candidates = np.flatnonzero(training[i] == 0)
        # Reverse ascending scores / descending indices: no score negation,
        # integer overflow or float64 rounding of distinct large integers.
        order = np.lexsort((-candidates, scores[i, candidates]))[::-1]
        top = candidates[order[:k]]
        positives = int(heldout[i].sum())
        hits = int(heldout[i, top].sum())
        eligible = positives > 0
        rows.append({'user_index': i, 'training_interactions': int(training[i].sum()),
                     'heldout_positives': positives, 'candidate_count': len(candidates),
                     'eligible': eligible, 'top_indices': top.tolist(), 'hits': hits,
                     'precision_at_k': hits/k if eligible else None,
                     'precision_available': hits/len(top) if eligible else None,
                     'recall': hits/positives if eligible else None})
    return {
        'protocol': RANKING_PROTOCOL, 'k': k, 'cold_threshold': cold_threshold,
        'overall': _summary(rows, k),
        'cohorts': {
            'zero': _summary([r for r in rows if r['training_interactions'] == 0], k),
            'sparse': _summary([r for r in rows if 0 < r['training_interactions'] < cold_threshold], k),
            'warm': _summary([r for r in rows if r['training_interactions'] >= cold_threshold], k),
            'cold': _summary([r for r in rows if r['training_interactions'] < cold_threshold], k),
        },
        'users': rows,
    }
