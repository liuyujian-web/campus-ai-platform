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


def kmeans(X, k, seed=42, iters=100, *, init='random'):
    """Lloyd updates; return (nearest labels, centers, sum squared distances).

    Existing positional arguments and random initialization remain supported.
    Every run performs at least one assignment/mean update before testing label
    stability. Ties use the first center; empty centers keep their old position.
    At the iteration limit, labels are reassigned to the returned centers, which
    need not yet equal the means of those final labels. No convergence claim.
    """
    X = _matrix(X)
    _integer(iters, 'iters', 1)
    C = initialize_centroids(X, k, seed=seed, init=init)
    labels = None
    for _ in range(iters):
        new = _squared_distances(X, C).argmin(axis=1)
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        with np.errstate(over='raise', invalid='raise'):
            for j in range(k):
                if (labels == j).any():
                    C[j] = X[labels == j].mean(axis=0)
    distances = _squared_distances(X, C)
    labels = distances.argmin(axis=1)
    with np.errstate(over='raise', invalid='raise'):
        inertia = float(distances[np.arange(len(X)), labels].sum())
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
