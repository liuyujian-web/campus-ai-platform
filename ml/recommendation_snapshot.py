"""Audit the frozen validation grid without rerunning its parameter search."""
import hashlib
import json
from pathlib import Path
import platform
import re

import numpy as np

from ml import recommendation_grid as G
from ml.data import build_matrix, social_edges
from ml.ranking import RANKING_PROTOCOL
from ml.recommend import MF_OPTIMIZER_VERSION, SOCIAL_MF_OPTIMIZER_VERSION


def _same(actual, expected):
    # Strict types too: JSON true/1 and 1.0/1 must not silently compare equal.
    options = {'sort_keys': True, 'ensure_ascii': False, 'allow_nan': False}
    if json.dumps(actual, **options) != json.dumps(expected, **options):
        raise ValueError('Frozen recommendation metadata or metrics differ.')


def _digest(value):
    if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise ValueError('Invalid saved fingerprint.')


def _summary(hits, training_degrees, validation_degrees, width, indices):
    eligible = [i for i in indices if validation_degrees[i] > 0]
    n = len(eligible)
    total = sum(hits[i] for i in eligible)
    positives = sum(validation_degrees[i] for i in eligible)
    returned = {i: min(G.K, width-training_degrees[i]) for i in eligible}
    return {
        'users': len(indices), 'eligible_users': n, 'excluded_no_holdout': len(indices)-n,
        'hits': total, 'heldout_positives': positives, 'fixed_slots': n*G.K,
        'returned_slots': sum(returned.values()), 'short_lists': sum(v<G.K for v in returned.values()),
        'precision_at_k': total/(n*G.K) if n else None,
        'precision_available_macro': sum(hits[i]/returned[i] for i in eligible)/n if n else None,
        'recall_macro': sum(hits[i]/validation_degrees[i] for i in eligible)/n if n else None,
        'recall_micro': total/positives if positives else None,
        'hit_rate': sum(hits[i]>0 for i in eligible)/n if n else None,
    }


def validate_recommendation_snapshot(report, data):
    """Check all declarations/hits/summaries/choices plus source bindings.

    This is consistency checking, not authentication of a saved experiment.
    Score/Top-K digests are syntactically checked here; the ablation entry point
    independently fits its anchor and matched MF to reproduce those digests.
    Returns the frozen analysis and three matrices/graph; does not mutate data.
    """
    try:
        _same([report['schema_version'], report['protocol'], report['ok'], report['status']],
              [1, G.PROTOCOL, True, 'warn'])
        a = report['analysis']
        _same([a['candidate_count'], a['ranking_protocol'], a['k'], a['cold_threshold']],
              [36, RANKING_PROTOCOL, G.K, G.COLD_THRESHOLD])
        _same(a['source_content_sha256'], G._fingerprint(data))
        _same(a['environment'], {'python': platform.python_version(), 'numpy': np.__version__})
        root = Path(__file__).resolve().parent
        _same(a['implementation_sha256'], {name: hashlib.sha256(
            (root/name).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
            for name in ('recommendation_grid.py', 'recommend.py', 'ranking.py', 'data.py', 'train.py')})
        R = build_matrix(data['inter'], len(data['users']), len(data['items']))
        tr, va, historical = G.recommendation_split(R)
        W = np.zeros((len(R), len(R)), dtype=np.float32)
        for i,j,w in social_edges(data['social'], len(R)):
            W[i,j] = W[j,i] = w
        np.fill_diagonal(W, 0.)
        _same(a['users'], sorted(row['user_id'] for row in data['users']))
        _same(a['items'], sorted(row['item_id'] for row in data['items']))
        _same(a['graph'], {'source': 'unchanged CSV symmetric float32 affinities; no interaction-derived edges',
                          'unordered_edges': int(np.count_nonzero(np.triu(W, 1))),
                          'matrix_sha256': G._fingerprint(W.tolist())})
        td, vd = tr.sum(axis=1).astype(int).tolist(), va.sum(axis=1).astype(int).tolist()
        matrices = {'train': tr, 'validation': va, 'historical_holdout': historical}
        _same(a['split'], {
            'shape': list(R.shape), 'historical_holdout_seed': 42, 'validation_seed': G.VALIDATION_SEED,
            'ratio_each_stage': .2,
            'policy': 'each stage per user: degree<2 all retained; otherwise max(1,floor(degree*0.2)) held out',
            'partitions': {name: {'pairs': int(matrix.sum()),
                                 'positive_users': int((matrix.sum(axis=1)>0).sum()),
                                 'matrix_sha256': G._fingerprint(matrix.tolist()),
                                 'indices_by_user': [np.flatnonzero(row).tolist() for row in matrix]}
                           for name,matrix in matrices.items()},
            'pairwise_overlapping_pairs': {'train_validation': 0, 'train_historical': 0, 'validation_historical': 0},
            'catalog_policy': 'all canonical items; nontraining items are candidates, no negative sampling',
            'training_user_degrees': td, 'validation_user_degrees': vd,
        })
        _same(a['budget'], {'popularity': 1, 'itemknn': 3, 'mf': 8, 'socialmf': 24,
                           'mf_social_core_grid': 'k={8,16}, lr={0.005,0.01}, lam={0.01,0.05}, epochs=40, seed=42',
                           'social_alphas': [0., .3, .6],
                           'interpretation': 'same core grid per alpha; unequal family trial counts and runtime, not equal tuning budgets'})
        rows = a['results']
        _same([{key: row[key] for key in ('candidate_id','model','params')} for row in rows],
              G.recommendation_candidates())
        groups = {'zero': [i for i,d in enumerate(td) if d==0],
                  'sparse': [i for i,d in enumerate(td) if 0<d<G.COLD_THRESHOLD],
                  'warm': [i for i,d in enumerate(td) if d>=G.COLD_THRESHOLD],
                  'cold': [i for i,d in enumerate(td) if d<G.COLD_THRESHOLD]}
        for row in rows:
            _same(row['optimizer'], {'mf': MF_OPTIMIZER_VERSION, 'socialmf': SOCIAL_MF_OPTIMIZER_VERSION}.get(row['model']))
            _digest(row['score_sha256'])
            ev = row['validation']
            _digest(ev['top_indices_sha256'])
            hits = ev['user_hits']
            if len(hits)!=len(R) or any(type(h) is not int or not 0<=h<=min(vd[i],G.K,R.shape[1]-td[i])
                                      for i,h in enumerate(hits)):
                raise ValueError('Invalid frozen per-user hit counts.')
            _same(ev['overall'], _summary(hits, td, vd, R.shape[1], list(range(len(R)))))
            _same(ev['cohorts'], {name: _summary(hits,td,vd,R.shape[1],ids) for name,ids in groups.items()})
        def rank(row):
            return row['validation']['overall']['precision_at_k'], row['validation']['overall']['recall_macro']
        chosen = max(rows, key=rank)
        selected = {name: max((row for row in rows if row['model']==name), key=rank)['candidate_id']
                    for name in ('popularity','itemknn','mf','socialmf')}
        _same(a['selection'], {
            'scope': 'validation only', 'primary': 'unrounded eligible-user fixed-K precision_at_k',
            'secondary': 'unrounded eligible-user recall_macro', 'ties': 'first declared candidate',
            'selected_candidate_id': chosen['candidate_id'], 'selected_by_model': selected,
            'tied_candidate_ids': [r['candidate_id'] for r in rows if rank(r)==rank(chosen)],
            'refit': False, 'historical_holdout_evaluated': False, 'new_independent_final_test_available': False,
        })
        return a, tr, va, historical, W
    except (KeyError, TypeError, IndexError, ValueError, ZeroDivisionError) as error:
        raise ValueError('Expected a complete, consistent recommendation grid bound to current inputs.') from error
