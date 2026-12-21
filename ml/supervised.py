"""课内四大有监督算法的极简实现(仅 numpy)。

约定: 输入 X (n_samples, n_features), y (n_samples,) 为整数标签。
所有模型都提供 fit / predict, 便于统一网格搜索。
"""
from numbers import Real

import numpy as np


LOGREG_OPTIMIZER_VERSION = 'mean_cross_entropy_l2_v1'


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _onehot(y, n_cls):
    Y = np.zeros((len(y), n_cls))
    Y[np.arange(len(y)), y] = 1.0
    return Y


def _softmax_loss_gradient(X, y, w, b, l2):
    """Mean cross-entropy + 0.5*l2*sum(w**2); y is a class-column index.

    Internal numeric kernel: validated nonempty arrays and float64 parameters.
    Shift logits before log-sum-exp; never take log of an underflowed probability.
    Bias is unregularized; the L2 gradient is not divided by sample count.
    """
    logits = X @ w + b
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    totals = exp.sum(axis=1, keepdims=True)
    loss = np.mean(np.log(totals[:, 0]) - shifted[np.arange(len(y)), y])
    loss += 0.5 * l2 * np.sum(w ** 2)
    residual = exp / totals
    residual[np.arange(len(y)), y] -= 1
    return float(loss), X.T @ residual / len(y) + l2 * w, residual.mean(axis=0)


class LogisticRegression:
    """多分类逻辑回归(softmax)。

    损失 = 平均交叉熵 + 0.5 * l2 * ||w||^2，偏置不正则化。
    固定轮数的全批量梯度下降；正学习率不保证任意数据上收敛。
    类别支持任意整数标签，概率列对应 classes_；每次 fit 从零初始化。
    """

    def __init__(self, lr=0.5, epochs=400, l2=0.01, record_history=False):
        self.lr, self.epochs, self.l2 = lr, epochs, l2
        self.record_history = record_history
        self._validate_parameters()

    def _validate_parameters(self):
        for name, value in (('lr', self.lr), ('l2', self.l2)):
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not np.isfinite(value) or value < 0 or (name == 'lr' and value == 0)):
                raise ValueError('lr must be finite and positive; l2 must be finite and nonnegative.')
        if type(self.epochs) is not int or self.epochs < 1:
            raise ValueError('epochs must be a positive integer.')
        if type(self.record_history) is not bool:
            raise ValueError('record_history must be a boolean.')

    @property
    def history_(self):
        """Snapshot copies: epoch 0 is initial; epoch k is after k updates.

        No holdout metrics, timing, checkpoint selection or early stopping.
        Disabled recording yields an empty list after fit.
        """
        if not hasattr(self, '_history'):
            raise ValueError('Fit logistic regression before reading history.')
        return [dict(row) for row in self._history]

    @staticmethod
    def _matrix(X):
        raw = np.asarray(X)
        if raw.dtype.kind not in 'iuf':
            raise ValueError('X must contain real numeric values.')
        X = np.asarray(raw, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] == 0 or not np.isfinite(X).all():
            raise ValueError('X must be a finite 2D matrix with at least one feature.')
        return X

    def fit(self, X, y):
        self._validate_parameters()
        X, y = self._matrix(X), np.asarray(y)
        if (len(X) == 0 or y.ndim != 1 or len(y) != len(X)
                or y.dtype.kind not in 'iu'):
            raise ValueError('Training needs nonempty X and one integer label per row.')
        classes, encoded = np.unique(y, return_inverse=True)
        d = X.shape[1]
        w = np.zeros((d, len(classes)))
        b = np.zeros(len(classes))
        history = []
        # Keep an earlier fitted model intact if a new fit fails.
        with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
            for epoch in range(self.epochs + int(self.record_history)):
                loss, grad_w, grad_b = _softmax_loss_gradient(X, encoded, w, b, self.l2)
                if not np.isfinite(loss):
                    raise FloatingPointError('Nonfinite logistic regression objective.')
                if self.record_history:
                    row = {'epoch': epoch, 'objective': loss,
                           'weight_gradient_l2': float(np.linalg.norm(grad_w)),
                           'bias_gradient_l2': float(np.linalg.norm(grad_b))}
                    if not all(np.isfinite(value) for value in row.values()):
                        raise FloatingPointError('Nonfinite logistic regression history.')
                    history.append(row)
                if epoch == self.epochs:
                    break
                w -= self.lr * grad_w
                b -= self.lr * grad_b
            if not np.isfinite(w).all() or not np.isfinite(b).all():
                raise FloatingPointError('Nonfinite logistic regression parameters.')
        self.w_, self.b_, self.classes_ = w, b, classes
        self.n_cls_, self.n_features_in_ = len(classes), d
        self._history, self.n_iter_ = history, self.epochs
        return self

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]

    def predict_proba(self, X):
        if not hasattr(self, 'classes_'):
            raise ValueError('Fit logistic regression before prediction.')
        X = self._matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Prediction feature count differs from training.')
        with np.errstate(over='raise', invalid='raise', under='ignore'):
            return _softmax(X @ self.w_ + self.b_)


class KNN:
    """K 近邻, 距离用欧氏距离, 投票时按距离倒数加权。"""

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_, self.y_ = X, np.asarray(y)
        return self

    def predict(self, X):
        out = []
        for row in X:
            d = np.sqrt(((self.X_ - row) ** 2).sum(axis=1))
            idx = np.argsort(d)[:self.k]
            w = 1.0 / (d[idx] + 1e-6)
            votes = {}
            for i, ww in zip(idx, w):
                votes[self.y_[i]] = votes.get(self.y_[i], 0) + ww
            out.append(max(votes, key=votes.get))
        return np.array(out)


class GaussianNB:
    """高斯朴素贝叶斯, 各类特征独立假设下取对数后验最大者。"""

    def fit(self, X, y):
        self.cls_ = np.unique(y)
        self.theta_, self.var_, self.prior_ = [], [], []
        for c in self.cls_:
            Xc = X[y == c]
            self.theta_.append(Xc.mean(axis=0))
            self.var_.append(Xc.var(axis=0) + 1e-9)
            self.prior_.append(len(Xc) / len(y))
        self.theta_ = np.array(self.theta_)
        self.var_ = np.array(self.var_)
        self.prior_ = np.array(self.prior_)
        return self

    def predict(self, X):
        logp = []
        for k in range(len(self.cls_)):
            t, v = self.theta_[k], self.var_[k]
            ll = -0.5 * (((X - t) ** 2) / v + np.log(v)).sum(axis=1)
            logp.append(ll + np.log(self.prior_[k]))
        return self.cls_[np.argmax(np.array(logp), axis=0)]


class DecisionTree:
    """CART 分类树, 基尼指数选择分裂点, 支持 max_depth 剪枝。"""

    def __init__(self, max_depth=6):
        self.max_depth = max_depth

    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        p = np.bincount(y) / len(y)
        return 1.0 - (p ** 2).sum()

    def _best_split(self, X, y):
        n, d = X.shape
        best = (None, None, 1e9)
        base = self._gini(y)
        for f in range(d):
            vals = np.unique(X[:, f])
            for v in vals:
                left = X[:, f] <= v
                if left.sum() < 2 or (~left).sum() < 2:
                    continue
                g = (left.sum() * self._gini(y[left])
                     + (~left).sum() * self._gini(y[~left])) / n
                if g < best[2]:
                    best = (f, v, g)
        return best

    def _build(self, X, y, depth):
        node = {"pred": int(np.bincount(y).argmax())}
        if depth >= self.max_depth or len(y) < 4:
            return node
        f, v, g = self._best_split(X, y)
        if f is None or g >= self._gini(y) - 1e-12:
            return node
        left = X[:, f] <= v
        node.update({"f": f, "v": v,
                     "left": self._build(X[left], y[left], depth + 1),
                     "right": self._build(X[~left], y[~left], depth + 1)})
        return node

    def fit(self, X, y):
        self.root_ = self._build(np.asarray(X), np.asarray(y), 0)
        return self

    def _one(self, x, node):
        while "f" in node:
            node = node["left"] if x[node["f"]] <= node["v"] else node["right"]
        return node["pred"]

    def predict(self, X):
        return np.array([self._one(x, self.root_) for x in X])


MODELS = {
    "logreg": LogisticRegression,
    "knn": KNN,
    "nb": GaussianNB,
    "tree": DecisionTree,
}
