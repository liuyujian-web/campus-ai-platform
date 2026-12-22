"""Validate a saved, complete clustering grid without fitting any models."""
from itertools import combinations
import math

import numpy as np

from ml.cluster import adjusted_rand_index
from ml.cluster_grid import INITIALIZATIONS, KS, PROTOCOL, SEEDS, _stats


def _number(value, lower=0, upper=None):
    if (type(value) not in (int, float) or not math.isfinite(value) or value < lower
            or (upper is not None and value > upper)):
        raise ValueError('Invalid numeric value in saved clustering grid.')


def validate_cluster_snapshot(report):
    """Check declared runs, histories, summaries and selection, not authenticity.

    A snapshot is a reviewed version-controlled input, not a signed artifact.
    This validates its internal consistency; binding to data and implementation
    is performed separately by the profiling entry point.
    """
    try:
        if report['ok'] is not True or report['schema_version'] != 1 or report['protocol'] != PROTOCOL:
            raise ValueError('Expected successful supported clustering grid.')
        analysis = report['analysis']
        config = {'ks': list(KS), 'seeds': list(SEEDS), 'initializations': list(INITIALIZATIONS),
                  'iters': 100, 'empty_action': 'farthest'}
        if analysis['configuration'] != config or analysis['run_count'] != 60:
            raise ValueError('Expected all 60 predeclared runs.')
        n, width = analysis['features']['shape']
        if any(type(value) is not int or value < 1 for value in (n, width)):
            raise ValueError('Invalid feature shape.')
        if analysis['user_ids'] != [f'u{i + 1:04d}' for i in range(n)]:
            raise ValueError('User order does not match matrix rows.')
        rows = analysis['results']
        if len(rows) != 60 or len(analysis['groups']) != 12:
            raise ValueError('Incomplete grid.')
        groups = []
        for init in INITIALIZATIONS:
            for k in KS:
                group_id = f'g{len(groups) + 1:03d}'
                runs = rows[len(groups) * 5:(len(groups) + 1) * 5]
                for offset, (seed, row) in enumerate(zip(SEEDS, runs)):
                    run_id = f'r{len(groups) * 5 + offset + 1:03d}'
                    if (row['run_id'], row['group_id'], row['init'], row['k'], row['seed']) != (
                            run_id, group_id, init, k, seed):
                        raise ValueError('Run configuration/order changed.')
                    labels, centers = np.asarray(row['labels']), np.asarray(row['centers'])
                    if (labels.shape != (n,) or labels.dtype.kind not in 'iu'
                            or not np.isin(labels, range(k)).all() or centers.shape != (k, width)
                            or centers.dtype.kind not in 'iuf' or not np.isfinite(centers).all()):
                        raise ValueError('Invalid saved labels/centers.')
                    _number(row['inertia'])
                    info = row['diagnostics']
                    sizes = np.bincount(labels, minlength=k).tolist()
                    effective = sum(size > 0 for size in sizes)
                    if (info['cluster_sizes'] != sizes or info['effective_k'] != effective
                            or info['requested_k'] != k or info['empty_action'] != 'farthest'
                            or info['empty_clusters'] != [i for i, size in enumerate(sizes) if not size]
                            or type(info['converged']) is not bool
                            or info['stop_reason'] != ('stable_assignments' if info['converged'] else 'iteration_limit')):
                        raise ValueError('Invalid run diagnostics.')
                    updates, history = info['n_iter'], info['history']
                    if (type(updates) is not int or not 1 <= updates <= 100
                            or (not info['converged'] and updates != 100)
                            or len(history) != updates + 1):
                        raise ValueError('Incomplete or inconsistent history.')
                    previous = None
                    for iteration, point in enumerate(history):
                        if type(point['iteration']) is not int or point['iteration'] != iteration:
                            raise ValueError('History iterations must be consecutive from zero.')
                        _number(point['inertia'])
                        if (type(point['effective_k']) is not int or not 1 <= point['effective_k'] <= k
                                or type(point['repairs']) is not int or not 0 <= point['repairs'] < k
                                or (iteration == 0 and point['repairs'] != 0)):
                            raise ValueError('Invalid history diagnostics.')
                        if previous is not None and point['inertia'] > previous + 1e-9 * max(1., previous):
                            raise ValueError('SSE history increased beyond numerical tolerance.')
                        previous = point['inertia']
                    if (history[-1]['inertia'] != row['inertia']
                            or history[-1]['effective_k'] != effective):
                        raise ValueError('History final state does not match returned model.')
                    reasons = []
                    if not info['converged']:
                        reasons.append('iteration_limit')
                    if effective != k:
                        reasons.append('effective_k_mismatch')
                    if 2 <= effective < n:
                        _number(row['silhouette'], -1, 1)
                    else:
                        if row['silhouette'] is not None:
                            raise ValueError('Undefined silhouette must be null.')
                        reasons.append('undefined_silhouette')
                    if row['ineligible_reasons'] != reasons or row['eligible'] is not (not reasons):
                        raise ValueError('Run eligibility changed.')
                pairs = [{'seed_a': left['seed'], 'seed_b': right['seed'],
                          'adjusted_rand_index': adjusted_rand_index(left['labels'], right['labels'])}
                         for left, right in combinations(runs, 2)]
                groups.append({
                    'group_id': group_id, 'init': init, 'k': k,
                    'run_ids': [row['run_id'] for row in runs],
                    'eligible': all(row['eligible'] for row in runs),
                    'eligible_seed_count': sum(row['eligible'] for row in runs),
                    'silhouette': _stats([row['silhouette'] for row in runs])
                                  if all(row['silhouette'] is not None for row in runs) else None,
                    'inertia': _stats([row['inertia'] for row in runs]),
                    'stability': {'pairs': pairs, 'summary': _stats([row['adjusted_rand_index'] for row in pairs])},
                })
        if analysis['groups'] != groups:
            raise ValueError('Stored group summaries do not reproduce.')
        chosen = max((row for row in groups if row['eligible']),
                     key=lambda row: (row['silhouette']['mean'], -row['silhouette']['std_population'], -row['k']),
                     default=None)
        representative = min((row for row in rows if chosen and row['group_id'] == chosen['group_id']),
                             key=lambda row: row['inertia'], default=None)
        selection = {
            'scope': 'all-interaction internal scores; no holdout',
            'eligibility': 'all declared seeds converged, achieved requested k, silhouette defined',
            'primary': 'highest unrounded mean silhouette over all declared seeds',
            'secondary': 'lowest population standard deviation of silhouette',
            'ties': 'smaller k, then first declared initialization',
            'selected_group_id': chosen['group_id'] if chosen else None,
            'representative_policy': 'lowest inertia within selected group; exact ties use first declared seed',
            'representative_run_id': representative['run_id'] if representative else None,
            'refit': False,
        }
        if analysis['selection'] != selection:
            raise ValueError('Frozen selection does not follow the declared protocol.')
        return analysis
    except (KeyError, TypeError, IndexError, ValueError) as error:
        raise ValueError('Expected a complete, internally consistent 60-run clustering snapshot.') from error
