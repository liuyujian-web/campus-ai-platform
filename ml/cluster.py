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


def kmeans(X, k, seed=42, iters=100, *, init='random', empty_action='farthest', return_info=False):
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
    """
    X = _matrix(X)
    _integer(iters, 'iters', 1)
    if not isinstance(empty_action, str) or empty_action not in ('farthest', 'keep'):
        raise ValueError('empty_action must be farthest or keep.')
    if type(return_info) is not bool:
        raise ValueError('return_info must be a boolean.')
    C = initialize_centroids(X, k, seed=seed, init=init)
    labels = _squared_distances(X, C).argmin(axis=1)
    repairs, blocked, converged = [], [], False
    for iteration in range(1, iters + 1):
        sizes = np.bincount(labels, minlength=k)
        with np.errstate(over='raise', invalid='raise'):
            for j in range(k):
                if sizes[j] > 0:
                    C[j] = X[labels == j].mean(axis=0)
        if empty_action == 'farthest':
            events, unresolved = _recover_empty_centers(X, C, sizes, iteration)
            repairs.extend(events)
            blocked.extend(unresolved)
        distances = _squared_distances(X, C)
        new = distances.argmin(axis=1)
        converged = np.array_equal(new, labels)
        labels = new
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
        }
    return labels, C, inertia


def silhouette(X, labels):
    """轮廓系数, 取值 [-1, 1], 越大表示簇内越紧、簇间越远。"""
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    if len(set(labels)) < 2:
        return 0.0
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    s = np.zeros(n)
    for i in range(n):
        same = labels == labels[i]
        same[i] = False
        if same.sum() == 0:
            s[i] = 0.0
            continue
        a = D[i, same].mean()
        b = min(D[i, labels == c].mean() for c in set(labels) if c != labels[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(s.mean())


def choose_k(X, ks=(2, 3, 4, 5, 6, 8), seed=42):
    """遍历候选 k, 返回 [(k, silhouette, inertia), ...]。"""
    return [(k, silhouette(X, kmeans(X, k, seed)[0]), kmeans(X, k, seed)[2])
            for k in ks]
