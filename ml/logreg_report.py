"""Training-only correctness diagnostics for the corrected softmax optimizer."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from ml.quality import check_data
from ml.supervised import LOGREG_OPTIMIZER_VERSION, LogisticRegression, _softmax_loss_gradient
from ml.text_features import LABELS, prepare_text_features
from ml.text_split import split_text_groups


def analyze_logreg_optimizer(data_dir='data', *, include_history=False):
    quality = check_data(data_dir)
    report = {
        'schema_version': 1, 'ok': quality['ok'], 'status': quality['status'],
        'quality': quality, 'analysis': None,
        'notes': [
            'Correctness diagnostics only; no validation/test features, predictions or scores are computed.',
            'Use the fixed seed=7 exact-text grouped training partition; fit vocabulary on training rows only.',
            'Mean cross-entropy + 0.5*l2*sum(w**2); grad_w=X.T@(P-Y)/n+l2*w; grad_b=mean(P-Y).',
            'Bias is not regularized; L2 is not divided by sample count.',
            'Fixed diagnostic settings lr=0.2, epochs=400, l2=0.01; no parameter search or early stopping.',
            'Duplicating every training row twice should preserve the mean-loss fit up to floating point error.',
            'Loss decrease on this fixed dataset is a diagnostic, not a convergence guarantee for arbitrary inputs.',
            'Historical supervised and supervised_grouped reports retain scores from older implementations.',
            'Training content fingerprint: rows sorted by text_id, UTF-8 JSON, ensure_ascii=False, '
            'sort_keys=True, separators=(",", ":").',
        ],
    }
    if not quality['ok']:
        return report
    try:
        with (Path(data_dir) / 'texts.csv').open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream, strict=True))
        training = split_text_groups(rows)['train']
        X, _, y, _, vectorizer = prepare_text_features(training, [])
        config = {'lr': 0.2, 'epochs': 400, 'l2': 0.01}
        model = LogisticRegression(**config, record_history=include_history).fit(X, y)
        repeated = LogisticRegression(**config).fit(np.tile(X, (2, 1)), np.tile(y, 2))
        # Translate fixed task labels into model probability-column indices.
        encoded = np.searchsorted(model.classes_, y)
        initial, _, _ = _softmax_loss_gradient(
            X, encoded, np.zeros_like(model.w_), np.zeros_like(model.b_), config['l2'])
        final, dw, db = _softmax_loss_gradient(X, encoded, model.w_, model.b_, config['l2'])
        w_error = float(np.max(np.abs(model.w_ - repeated.w_)))
        b_error = float(np.max(np.abs(model.b_ - repeated.b_)))
        checks = {'finite_parameters': bool(np.isfinite(model.w_).all() and np.isfinite(model.b_).all()),
                  'objective_decreased': bool(final < initial),
                  'repeat_fit_equal_at_1e_12': bool(w_error <= 1e-12 and b_error <= 1e-12)}
        source = json.dumps(training, ensure_ascii=False, sort_keys=True,
                            separators=(',', ':')).encode('utf-8')
        report['analysis'] = {
            'optimizer': LOGREG_OPTIMIZER_VERSION, 'config': config,
            'scope': 'training rows only', 'labels': list(LABELS),
            'training_rows': len(training), 'training_groups': len({row['text'] for row in training}),
            'training_content_sha256': hashlib.sha256(source).hexdigest(),
            'vocabulary_size': len(vectorizer.feature_names_), 'model_classes': model.classes_.tolist(),
            'initial_objective': initial, 'final_objective': final,
            'final_weight_gradient_l2': float(np.linalg.norm(dw)),
            'final_bias_gradient_l2': float(np.linalg.norm(db)),
            'repeated_rows': 2 * len(training),
            'repeat_max_abs_weight_difference': w_error, 'repeat_max_abs_bias_difference': b_error,
            'checks': checks,
        }
        if include_history:
            report['analysis']['history'] = model.history_
            report['analysis']['completed_updates'] = model.n_iter_
        if not all(checks.values()):
            report.update(ok=False, status='fail')
    except (OSError, UnicodeError, csv.Error, KeyError, ValueError, FloatingPointError) as error:
        report.update(ok=False, status='fail',
                      error=f'Cannot verify logistic optimizer ({type(error).__name__}).')
    return report


def analyze_logreg_training(data_dir='data'):
    """Same fixed training diagnostic, now with all post-update checkpoints."""
    report = analyze_logreg_optimizer(data_dir, include_history=True)
    report['notes'] += [
        'History epoch 0 is zero initialization; epoch k is the state after exactly k updates.',
        'Each objective and both gradient L2 norms describe the same parameter state.',
        'All 401 states are logged, including the final state after 400 updates; no checkpoint is selected.',
        'History has no timestamps; floating point details may vary across NumPy/BLAS platforms.',
    ]
    return report
