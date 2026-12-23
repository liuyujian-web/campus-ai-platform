"""三种推荐算法: ItemKNN 基线、矩阵分解 MF、社交正则矩阵分解 SocialMF。

评分统一约定: 输出 (n_users, n_items) 的预测分矩阵, 未交互位置为待推荐候选。
"""
import numpy as np


MF_OPTIMIZER_VERSION = 'observed_sum_global_l2_simultaneous_sgd_v1'
SOCIAL_MF_OPTIMIZER_VERSION = 'observed_global_l2_sgd_then_synchronous_graph_v1'


def _mf_matrix(R):
    values = np.asarray(R)
    if (values.ndim != 2 or min(values.shape) == 0 or values.dtype.kind not in 'iuf'
            or not np.isfinite(values).all() or (values < 0).any()):
        raise ValueError('R must be a nonempty finite nonnegative real matrix.')
    return values.astype(np.float64, copy=False)


def _mf_parameters(k, epochs, lr, lam, seed, record_history):
    for name, value, low in (('k', k, 1), ('epochs', epochs, 1), ('seed', seed, 0)):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < low):
            raise ValueError(f'{name} must be an integer >= {low}.')
    for name, value, positive in (('lr', lr, True), ('lam', lam, False)):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value) or value < 0 or (positive and value == 0)):
            raise ValueError(f'{name} must be finite and {"positive" if positive else "nonnegative"}.')
    if type(record_history) is not bool:
        raise ValueError('record_history must be a boolean.')


def _mf_pair_gradient(target, p, q, lam, user_degree, item_degree):
    """Gradient of one observed-pair component, both at the same old state."""
    error = p @ q - target
    return error * q + (lam / user_degree) * p, error * p + (lam / item_degree) * q


def _mf_loss_gradient(R, P, Q, lam):
    """Half SUM observed squared error + half global L2, never fit zero targets."""
    with np.errstate(over='raise', invalid='raise'):
        residual = np.where(R > 0, P @ Q.T - R, 0.)
        data_loss = float(.5 * np.sum(residual ** 2))
        penalty = float(.5 * lam * (np.sum(P ** 2) + np.sum(Q ** 2)))
        dP, dQ = residual @ Q + lam * P, residual.T @ P + lam * Q
        objective = data_loss + penalty
    if not np.isfinite(objective) or not np.isfinite(dP).all() or not np.isfinite(dQ).all():
        raise FloatingPointError('Nonfinite MF objective or gradient.')
    return objective, data_loss, penalty, dP, dQ


def mf_loss_gradient(R, P, Q, lam=0.05):
    """Validated objective/full gradients for numeric verification, not training.

    Missing R==0 entries have no reconstruction term. Positive values are
    observed targets, not confidence weights. Returned gradients are sums.
    """
    R = _mf_matrix(R)
    P, Q = np.asarray(P), np.asarray(Q)
    _mf_parameters(1, 1, .01, lam, 0, False)
    if (P.ndim != 2 or Q.ndim != 2 or P.shape[0] != R.shape[0] or Q.shape[0] != R.shape[1]
            or P.shape[1] < 1 or P.shape[1] != Q.shape[1]
            or any(value.dtype.kind not in 'iuf' or not np.isfinite(value).all() for value in (P, Q))):
        raise ValueError('P/Q must be finite real factor matrices aligned with R.')
    return _mf_loss_gradient(R, P.astype(float, copy=False), Q.astype(float, copy=False), lam)


class Popularity:
    """最热物品基线, 用于确认评测流程本身没问题。"""

    def fit(self, R):
        self.pop_ = R.sum(axis=0)
        return self

    def score(self, R):
        return np.tile(self.pop_, (R.shape[0], 1))


class ItemKNN:
    """物品协同过滤: 用物品共现相似度把用户已交互物品的分值传播开。"""

    def __init__(self, topk=30):
        self.topk = topk

    def fit(self, R):
        # 物品相似度用余弦相似度, 避免热门物品把分数拉高
        num = R.T @ R
        norm = np.sqrt((R ** 2).sum(axis=0))
        self.S_ = num / (norm[:, None] * norm[None, :] + 1e-9)
        np.fill_diagonal(self.S_, 0.0)
        return self

    def score(self, R):
        S = self.S_.copy()
        for j in range(S.shape[0]):
            if self.topk < S.shape[0]:
                keep = np.argsort(S[j])[::-1][:self.topk]
                mask = np.zeros(S.shape[0], dtype=bool)
                mask[keep] = True
                S[j, ~mask] = 0.0
        return R @ S


class MF:
    """Positive-only MF: .5*sum_observed(error²) + .5*lam*(||P||²+||Q||²).

    Deterministic row/column-order SGD, with simultaneous old-state pair
    gradients. Distribute global L2 over each factor's observed degree, so the
    sum of component objectives equals the stated objective, not degree-weighted
    L2. Unobserved factors receive one regularization-only step per epoch.
    No negative samples, biases, early stopping or best-checkpoint selection.
    """

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, seed=42, *, record_history=False):
        _mf_parameters(k, epochs, lr, lam, seed, record_history)
        self.k, self.epochs, self.lr, self.lam, self.seed = k, epochs, lr, lam, seed
        self.record_history = record_history

    def fit(self, R):
        _mf_parameters(self.k, self.epochs, self.lr, self.lam, self.seed, self.record_history)
        R = _mf_matrix(R)
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        P = rng.normal(0, 0.1, (n, self.k))
        Q = rng.normal(0, 0.1, (m, self.k))
        observed = R > 0
        user_degree, item_degree = observed.sum(axis=1), observed.sum(axis=0)
        pairs = np.argwhere(observed)
        history = []

        def checkpoint(epoch):
            objective, reconstruction, penalty, dP, dQ = _mf_loss_gradient(R, P, Q, self.lam)
            with np.errstate(over='raise', invalid='raise'):
                pnorm, qnorm = float(np.linalg.norm(dP)), float(np.linalg.norm(dQ))
            if not np.isfinite(pnorm) or not np.isfinite(qnorm):
                raise FloatingPointError('Nonfinite MF gradient norm.')
            history.append({'epoch': epoch, 'objective': objective, 'reconstruction': reconstruction,
                            'regularization': penalty, 'user_gradient_l2': pnorm, 'item_gradient_l2': qnorm})

        if self.record_history:
            checkpoint(0)
        with np.errstate(over='raise', invalid='raise'):
            for epoch in range(1, self.epochs + 1):
                for i, j in pairs:
                    # Both expressions use copies from BEFORE either update.
                    p, q = P[i].copy(), Q[j].copy()
                    dP, dQ = _mf_pair_gradient(R[i, j], p, q, self.lam, user_degree[i], item_degree[j])
                    P[i], Q[j] = p - self.lr * dP, q - self.lr * dQ
                P[user_degree == 0] *= 1 - self.lr * self.lam
                Q[item_degree == 0] *= 1 - self.lr * self.lam
                if not np.isfinite(P).all() or not np.isfinite(Q).all():
                    raise FloatingPointError('Nonfinite MF factors.')
                if self.record_history:
                    checkpoint(epoch)
        # Commit the fitted state only after the complete run succeeds.
        self.P_, self.Q_ = P, Q
        self.n_iter_, self.history_ = int(self.epochs), history
        self.optimizer_version_ = MF_OPTIMIZER_VERSION
        return self

    def score(self, R):
        if not hasattr(self, 'P_'):
            raise ValueError('Fit MF before scoring.')
        R = _mf_matrix(R)
        if R.shape != (len(self.P_), len(self.Q_)):
            raise ValueError('Scoring shape must match the fitted users/items.')
        with np.errstate(over='raise', invalid='raise'):
            result = self.P_ @ self.Q_.T
        if not np.isfinite(result).all():
            raise FloatingPointError('Nonfinite MF scores.')
        return result


def _social_parameters(alpha):
    if (isinstance(alpha, (bool, np.bool_))
            or not isinstance(alpha, (int, float, np.integer, np.floating))
            or not np.isfinite(alpha) or alpha < 0):
        raise ValueError('alpha must be finite and nonnegative.')


def _social_graph(W, n_users):
    """Symmetric affinity A=(W+W.T)/2; self links have zero pairwise loss."""
    W = np.asarray(W)
    if (W.shape != (n_users, n_users) or W.dtype.kind not in 'iuf'
            or not np.isfinite(W).all() or (W < 0).any()):
        raise ValueError('W must be a finite nonnegative real user-by-user matrix.')
    W = W.astype(np.float64, copy=False)
    with np.errstate(over='raise', invalid='raise'):
        A = .5 * W + .5 * W.T
    np.fill_diagonal(A, 0.)
    left, right = np.nonzero(np.triu(A, 1))
    return left, right, A[left, right]


def _social_loss_gradient(P, graph, alpha):
    # Each unordered edge occurs once: alpha/2 * Aij * ||Pi-Pj||².
    gradient = np.zeros_like(P)
    if alpha == 0 or not len(graph[0]):
        return 0., gradient
    left, right, weight = graph
    with np.errstate(over='raise', invalid='raise'):
        difference = P[left] - P[right]
        scaled = (alpha * weight)[:, None] * difference
        penalty = float(.5 * np.sum(scaled * difference))
        np.add.at(gradient, left, scaled)
        np.add.at(gradient, right, -scaled)
    if not np.isfinite(penalty) or not np.isfinite(gradient).all():
        raise FloatingPointError('Nonfinite social objective or gradient.')
    return penalty, gradient


def _social_mf_loss_gradient(R, P, Q, graph, lam, alpha):
    objective, reconstruction, penalty, dP, dQ = _mf_loss_gradient(R, P, Q, lam)
    social, social_gradient = _social_loss_gradient(P, graph, alpha)
    with np.errstate(over='raise', invalid='raise'):
        objective += social
        dP = dP + social_gradient
    if not np.isfinite(objective) or not np.isfinite(dP).all():
        raise FloatingPointError('Nonfinite SocialMF objective or gradient.')
    return objective, reconstruction, penalty, social, dP, dQ


def social_mf_loss_gradient(R, P, Q, W, lam=.05, alpha=.6):
    """MF objective + alpha/4 * sum_ordered Wuv*||Pu-Pv||² and full gradients.

    Both incoming/outgoing edges contribute; asymmetric weights are averaged.
    For symmetric W, each unordered edge has coefficient alpha/2, not alpha.
    """
    # Reuse the public MF input contract before evaluating the social term.
    mf_loss_gradient(R, P, Q, lam)
    _social_parameters(alpha)
    R, P, Q = _mf_matrix(R), np.asarray(P, dtype=float), np.asarray(Q, dtype=float)
    return _social_mf_loss_gradient(R, P, Q, _social_graph(W, len(P)), lam, alpha)


class SocialMF(MF):
    """Observed-only MF SGD followed by one synchronous social step per epoch.

    Social loss is alpha/4 * sum_ordered Wuv*||Pu-Pv||². Its descent step
    subtracts alpha*L(A)@P, where A=(W+W.T)/2 and diagonal links are ignored.
    No degree normalization. alpha=0 or an empty graph reproduces MF exactly.
    """

    def __init__(self, k=16, epochs=60, lr=.01, lam=.05, alpha=.6, seed=42, *, record_history=False):
        super().__init__(k, epochs, lr, lam, seed, record_history=record_history)
        _social_parameters(alpha)
        self.alpha = alpha

    def fit(self, R, W):
        _mf_parameters(self.k, self.epochs, self.lr, self.lam, self.seed, self.record_history)
        _social_parameters(self.alpha)
        R = _mf_matrix(R)
        graph = _social_graph(W, R.shape[0])
        rng = np.random.default_rng(self.seed)
        P = rng.normal(0, .1, (R.shape[0], self.k))
        Q = rng.normal(0, .1, (R.shape[1], self.k))
        observed = R > 0
        user_degree, item_degree = observed.sum(axis=1), observed.sum(axis=0)
        pairs, history = np.argwhere(observed), []

        def checkpoint(epoch):
            objective, reconstruction, penalty, social, dP, dQ = _social_mf_loss_gradient(
                R, P, Q, graph, self.lam, self.alpha)
            with np.errstate(over='raise', invalid='raise'):
                pnorm, qnorm = float(np.linalg.norm(dP)), float(np.linalg.norm(dQ))
            if not np.isfinite(pnorm) or not np.isfinite(qnorm):
                raise FloatingPointError('Nonfinite SocialMF gradient norm.')
            history.append({'epoch': epoch, 'objective': objective, 'reconstruction': reconstruction,
                            'regularization': penalty, 'social': social,
                            'user_gradient_l2': pnorm, 'item_gradient_l2': qnorm})

        if self.record_history:
            checkpoint(0)
        with np.errstate(over='raise', invalid='raise'):
            for epoch in range(1, self.epochs + 1):
                for i, j in pairs:
                    p, q = P[i].copy(), Q[j].copy()
                    dP, dQ = _mf_pair_gradient(R[i, j], p, q, self.lam, user_degree[i], item_degree[j])
                    P[i], Q[j] = p - self.lr * dP, q - self.lr * dQ
                P[user_degree == 0] *= 1 - self.lr * self.lam
                Q[item_degree == 0] *= 1 - self.lr * self.lam
                if self.alpha and len(graph[0]):
                    # Compute ALL users' gradients before changing ANY user.
                    _, gradient = _social_loss_gradient(P, graph, self.alpha)
                    P = P - self.lr * gradient
                if not np.isfinite(P).all() or not np.isfinite(Q).all():
                    raise FloatingPointError('Nonfinite SocialMF factors.')
                if self.record_history:
                    checkpoint(epoch)
        self.P_, self.Q_ = P, Q
        self.n_iter_, self.history_ = int(self.epochs), history
        self.optimizer_version_ = SOCIAL_MF_OPTIMIZER_VERSION
        return self


def precision_at_k(R_train, R_test, S, k=10):
    """P@K: 在留出集上统计, 候选池排除训练集已交互物品。"""
    n = R_train.shape[0]
    hit = 0.0
    for i in range(n):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (n * k))


def recall_at_k(R_train, R_test, S, k=10):
    hit, total = 0.0, float(R_test.sum())
    for i in range(R_train.shape[0]):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / total) if total else 0.0


def cold_start_users(R_train, R_test, S, k=10, min_inter=3):
    """训练集交互数少于 min_inter 的用户视为冷启动用户, 单独统计 P@K。"""
    cold = np.where((R_train > 0).sum(axis=1) < min_inter)[0]
    if len(cold) == 0:
        return 0.0, 0
    hit = 0.0
    for i in cold:
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (len(cold) * k)), int(len(cold))
