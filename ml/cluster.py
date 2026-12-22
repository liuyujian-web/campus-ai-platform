"""K-Means 与轮廓系数, 用于用户分群与分群数选择。"""
import numpy as np


def _matrix(X):
    X = np.asarray(X)
    if (X.ndim != 2 or min(X.shape) == 0 or X.dtype.kind not in 'iuf'
            or not np.isfinite(X).all()):
        raise ValueError('X must be a nonempty finite real numeric matrix.')
    return X.astype(np.float64, copy=False)


def _integer(value, name, lower, upper=None):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or value < lower or (upper is not None and value > upper)):
        raise ValueError(f'{name} must be an integer in the supported range.')


def _squared_distances(X, centers):
    # Fail explicitly on finite but unrepresentably large distances.
    with np.errstate(over='raise', invalid='raise'):
        return ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)


def initialize_centroids(X, k, *, seed=42, init='random'):
    """Sample distinct row indices using random or sequential D² seeding.

    K-Means++ chooses the first row uniformly, then samples proportional to
    squared distance to the nearest chosen center. When all distances are zero,
    choose the first unselected row, without consuming randomness. Distinct
    indices need not have distinct values; no empty-cluster repair is implied.
    """
    X = _matrix(X)
    _integer(k, 'k', 1, len(X))
    _integer(seed, 'seed', 0)
    if not isinstance(init, str) or init not in ('random', 'kmeans++'):
        raise ValueError('init must be random or kmeans++.')
    rng = np.random.default_rng(seed)
    if init == 'random':
        return X[rng.choice(len(X), k, replace=False)].copy()
    indices = [int(rng.integers(len(X)))]
    nearest = _squared_distances(X, X[indices]).ravel()
    for _ in range(1, k):
        maximum = nearest.max()
        if maximum == 0:
            index = next(i for i in range(len(X)) if i not in indices)
        else:
            # Scaling preserves probabilities while avoiding sum overflow.
            weights = nearest / maximum
            index = int(rng.choice(len(X), p=weights / weights.sum()))
        indices.append(index)
        nearest = np.minimum(nearest, _squared_distances(X, X[[index]]).ravel())
    return X[indices].copy()


def _recover_empty_centers(X, centers, sizes, iteration):
    """Add centers at the farthest residual, leaving occupied means intact.

    Candidate distances are recomputed against occupied means plus every center
    already recovered this round. A singleton mean has zero residual, so it
    cannot be selected while a positive-residual candidate exists. No forced
    label movement, jitter, random retry or distinctness tolerance is used.
    """
    empty = np.flatnonzero(sizes == 0)
    events, blocked = [], []
    if len(empty) == 0:
        return events, blocked
    nearest = _squared_distances(X, centers[sizes > 0]).min(axis=1)
    for offset, cluster in enumerate(empty):
        index = int(nearest.argmax())  # first original row wins exact ties
        residual = float(nearest[index])
        if residual == 0:
            blocked.append({'iteration': iteration, 'clusters': empty[offset:].tolist(),
                            'reason': 'no_positive_squared_distance'})
            break
        centers[cluster] = X[index]
        events.append({'iteration': iteration, 'cluster': int(cluster),
                       'sample_index': index, 'squared_distance': residual})
        nearest = np.minimum(nearest, _squared_distances(X, X[[index]]).ravel())
    return events, blocked


def kmeans(X, k, seed=42, iters=100, *, init='random', empty_action='farthest',
           return_info=False, record_history=False):
    """Lloyd updates; return (nearest labels, centers, sum squared distances).

    Existing positional arguments and random initialization remain supported.
    Every run performs at least one assignment/mean update before testing label
    stability. Ties use the first center. Empty centers are recovered at the
    farthest positive residual by default; empty_action='keep' preserves the
    previous policy. Duplicate values may leave fewer occupied clusters than k.
    At the iteration limit, labels are reassigned to the returned centers, which
    need not yet equal the means of those final labels. return_info=True appends
    diagnostics as a fourth return value; convergence means stable assignments,
    not a guarantee of k occupied clusters or of a global optimum.
    record_history=True requires return_info=True and records initialization
    plus every completed update; recording never selects a checkpoint.
    """
    X = _matrix(X)
    _integer(iters, 'iters', 1)
    if not isinstance(empty_action, str) or empty_action not in ('farthest', 'keep'):
        raise ValueError('empty_action must be farthest or keep.')
    if type(return_info) is not bool:
        raise ValueError('return_info must be a boolean.')
    if type(record_history) is not bool or (record_history and not return_info):
        raise ValueError('record_history requires a boolean and return_info=True.')
    C = initialize_centroids(X, k, seed=seed, init=init)
    distances = _squared_distances(X, C)
    labels = distances.argmin(axis=1)
    repairs, blocked, converged = [], [], False
    history = []

    def checkpoint(iteration, repair_count):
        with np.errstate(over='raise', invalid='raise'):
            value = float(distances[np.arange(len(X)), labels].sum())
        history.append({'iteration': iteration, 'inertia': value,
                        'effective_k': int(len(np.unique(labels))), 'repairs': repair_count})

    if record_history:
        checkpoint(0, 0)
    for iteration in range(1, iters + 1):
        repair_count = 0
        sizes = np.bincount(labels, minlength=k)
        with np.errstate(over='raise', invalid='raise'):
            for j in range(k):
                if sizes[j] > 0:
                    C[j] = X[labels == j].mean(axis=0)
        if empty_action == 'farthest':
            events, unresolved = _recover_empty_centers(X, C, sizes, iteration)
            repairs.extend(events)
            blocked.extend(unresolved)
            repair_count = len(events)
        distances = _squared_distances(X, C)
        new = distances.argmin(axis=1)
        converged = np.array_equal(new, labels)
        labels = new
        if record_history:
            checkpoint(iteration, repair_count)
        if converged:
            break
    with np.errstate(over='raise', invalid='raise'):
        inertia = float(distances[np.arange(len(X)), labels].sum())
    if return_info:
        sizes = np.bincount(labels, minlength=k)
        distinct = int(len(np.unique(X, axis=0)))
        return labels, C, inertia, {
            'empty_action': empty_action, 'n_iter': iteration, 'converged': bool(converged),
            'stop_reason': 'stable_assignments' if converged else 'iteration_limit',
            'requested_k': int(k), 'effective_k': int(np.count_nonzero(sizes)),
            'distinct_rows': distinct, 'distinct_rows_below_k': bool(distinct < k),
            'cluster_sizes': sizes.tolist(), 'empty_clusters': np.flatnonzero(sizes == 0).tolist(),
            'repair_events': repairs, 'blocked_repairs': blocked,
            **({'history': history} if record_history else {}),
        }
    return labels, C, inertia


def _labels(labels, n):
    values = np.asarray(labels)
    if values.ndim != 1 or len(values) != n or values.dtype.kind not in 'iu':
        raise ValueError('Labels must be a one-dimensional integer array aligned with X.')
    return values


def silhouette_samples(X, labels):
    """Euclidean silhouette per row; singleton and a=b=0 scores are zero.

    Require 2 <= occupied clusters <= n-1. Cluster IDs may be arbitrary integers;
    they do not define distances. Undefined partitions raise ValueError.
    """
    X = _matrix(X)
    labels = _labels(labels, len(X))
    classes, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if not 2 <= len(classes) < len(X):
        raise ValueError('Silhouette requires 2..n-1 occupied clusters.')
    distances = np.sqrt(_squared_distances(X, X))
    means = np.column_stack([distances[:, inverse == j].mean(axis=1) for j in range(len(classes))])
    indices = np.arange(len(X))
    own_counts = counts[inverse]
    a = np.zeros(len(X))
    np.divide(means[indices, inverse] * own_counts, own_counts - 1,
              out=a, where=own_counts > 1)
    means[indices, inverse] = np.inf
    b = means.min(axis=1)
    scale = np.maximum(a, b)
    scores = np.zeros(len(X))
    np.divide(b - a, scale, out=scores, where=(own_counts > 1) & (scale > 0))
    return scores


def silhouette(X, labels):
    """Mean Euclidean silhouette; undefined partitions raise ValueError."""
    return float(silhouette_samples(X, labels).mean())


def adjusted_rand_index(left, right):
    """Pair-count adjusted Rand index, invariant to integer cluster names.

    Identical trivial partitions (one cluster or all singletons) score 1.
    Chance-level partitions score near 0; negative scores are valid.
    """
    left = np.asarray(left)
    if left.ndim != 1 or len(left) == 0:
        raise ValueError('ARI requires nonempty aligned integer labels.')
    left, right = _labels(left, len(left)), _labels(right, len(left))
    _, a = np.unique(left, return_inverse=True)
    _, b = np.unique(right, return_inverse=True)
    table = np.zeros((int(a.max()) + 1, int(b.max()) + 1), dtype=np.int64)
    np.add.at(table, (a, b), 1)

    def pairs(values):
        return sum(int(value) * (int(value) - 1) // 2 for value in values)

    total = len(left) * (len(left) - 1) // 2
    if total == 0:
        return 1.
    row_pairs, column_pairs = pairs(table.sum(axis=1)), pairs(table.sum(axis=0))
    expected = row_pairs * column_pairs / total
    denominator = (row_pairs + column_pairs) / 2 - expected
    return float((pairs(table.ravel()) - expected) / denominator) if denominator else 1.


def choose_k(X, ks=(2, 3, 4, 5, 6, 8), seed=42, *, init='random', iters=100, empty_action='farthest'):
    """One fit per k; return [(k, silhouette, inertia), ...] in input order.

    Requested k must be distinct integers in 2..n-1. If an achieved partition
    has undefined silhouette, fail explicitly instead of assigning a fake zero.
    """
    X, ks = _matrix(X), list(ks)
    if not ks:
        raise ValueError('Provide at least one candidate k.')
    for k in ks:
        _integer(k, 'k', 2, len(X) - 1)
    if len(set(ks)) != len(ks):
        raise ValueError('Candidate k values must be distinct.')
    results = []
    for k in ks:
        labels, _, inertia = kmeans(X, k, seed, iters, init=init, empty_action=empty_action)
        results.append((int(k), silhouette(X, labels), inertia))
    return results
