"""Independent numeric checks for observed-only MF and train-only reporting."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from ml import recommend as RC
from ml import mf_report
from ml.data import build_matrix, load_all
from ml.train import _leave_out


ROOT = Path(__file__).resolve().parents[1]


def reference_loss(R, P, Q, lam):
    # Scalar loops: deliberately independent of the production residual kernel.
    residual = sum((sum(P[i, h] * Q[j, h] for h in range(P.shape[1])) - R[i, j]) ** 2
                   for i in range(R.shape[0]) for j in range(R.shape[1]) if R[i, j] > 0)
    regularization = sum(v * v for v in P.ravel()) + sum(v * v for v in Q.ravel())
    return .5 * residual + .5 * lam * regularization


class MFGradientTests(unittest.TestCase):
    def test_hand_calculated_pair_updates_use_both_old_factors(self):
        rng = Mock()
        rng.normal.side_effect = [np.array([[.2]]), np.array([[.4]])]
        with patch.object(RC.np.random, 'default_rng', return_value=rng):
            model = RC.MF(k=1, epochs=1, lr=.1, lam=.5).fit([[1.]])
        # error=.08-1=-.92; dP=-.92*.4+.5*.2=-.268;
        # dQ=-.92*.2+.5*.4=.016, not using newly updated P=.2268.
        np.testing.assert_allclose(model.P_, [[.2268]], atol=1e-15)
        np.testing.assert_allclose(model.Q_, [[.3984]], atol=1e-15)

    def test_pair_component_gradient_matches_finite_differences(self):
        p, q, lam, du, di = np.array([.2, -.1]), np.array([-.3, .7]), .4, 3, 2
        def loss(p, q):
            return .5 * (p @ q - 1.5) ** 2 + .5 * lam * (p @ p / du + q @ q / di)
        dp, dq = RC._mf_pair_gradient(1.5, p, q, lam, du, di)
        for factor, other, gradient, first in ((p, q, dp, True), (q, p, dq, False)):
            for i in range(len(factor)):
                plus, minus = factor.copy(), factor.copy()
                plus[i] += 1e-6
                minus[i] -= 1e-6
                numeric = ((loss(plus, other) - loss(minus, other)) if first
                           else (loss(other, plus) - loss(other, minus))) / 2e-6
                self.assertAlmostEqual(gradient[i], numeric, places=9)

    def test_full_objective_gradients_match_independent_numeric_reference(self):
        R = np.array([[1., 0., 2.], [0., 1., 0.], [0., 0., 0.]])
        rng = np.random.default_rng(8)
        for lam in (0., .3):
            P, Q = rng.normal(size=(3, 2)), rng.normal(size=(3, 2))
            loss, reconstruction, penalty, dP, dQ = RC.mf_loss_gradient(R, P, Q, lam)
            self.assertAlmostEqual(loss, reference_loss(R, P, Q, lam))
            self.assertAlmostEqual(loss, reconstruction + penalty)
            for param, gradient in ((P, dP), (Q, dQ)):
                for index in np.ndindex(param.shape):
                    old = param[index]
                    param[index] = old + 1e-6
                    plus = reference_loss(R, P, Q, lam)
                    param[index] = old - 1e-6
                    minus = reference_loss(R, P, Q, lam)
                    param[index] = old
                    self.assertAlmostEqual(gradient[index], (plus - minus) / 2e-6, places=7)

    def test_degree_distributed_components_sum_to_global_l2_gradient(self):
        R = np.array([[1., 2., 0.], [0., 1., 0.], [0., 0., 0.]])
        P, Q = np.array([[.2], [.4], [.7]]), np.array([[.3], [.6], [.9]])
        lam = .5
        accumulated_p, accumulated_q = np.zeros_like(P), np.zeros_like(Q)
        component_loss = 0.
        du, di = (R > 0).sum(axis=1), (R > 0).sum(axis=0)
        for i, j in np.argwhere(R > 0):
            dp, dq = RC._mf_pair_gradient(R[i, j], P[i], Q[j], lam, du[i], di[j])
            accumulated_p[i] += dp
            accumulated_q[j] += dq
            component_loss += (.5 * (P[i] @ Q[j] - R[i, j]) ** 2
                               + .5 * lam * ((P[i] @ P[i]) / du[i] + (Q[j] @ Q[j]) / di[j]))
        accumulated_p[du == 0] += lam * P[du == 0]
        accumulated_q[di == 0] += lam * Q[di == 0]
        component_loss += .5 * lam * (np.sum(P[du == 0] ** 2) + np.sum(Q[di == 0] ** 2))
        loss, _, _, dp, dq = RC.mf_loss_gradient(R, P, Q, lam)
        self.assertAlmostEqual(component_loss, loss)
        np.testing.assert_allclose(accumulated_p, dp)
        np.testing.assert_allclose(accumulated_q, dq)

    def test_zero_entries_have_no_reconstruction_term_or_gradient(self):
        loss, reconstruction, penalty, dp, dq = RC.mf_loss_gradient(
            [[1., 0.]], [[2.]], [[.5], [100.]], lam=0.)
        self.assertEqual(loss, 0.)
        self.assertEqual(reconstruction, 0.)
        np.testing.assert_array_equal(dp, [[0.]])
        np.testing.assert_array_equal(dq, [[0.], [0.]])

    def test_global_l2_is_not_scaled_by_number_of_observed_pairs(self):
        R, P, Q = np.array([[1., 0.], [1., 1.]]), np.array([[.2], [.3]]), np.array([[.4], [.5]])
        a, _, _, ap, aq = RC.mf_loss_gradient(R, P, Q, lam=0.)
        b, _, _, bp, bq = RC.mf_loss_gradient(R, P, Q, lam=.4)
        self.assertAlmostEqual(b - a, .2 * (np.sum(P**2) + np.sum(Q**2)))
        np.testing.assert_allclose(bp - ap, .4 * P)
        np.testing.assert_allclose(bq - aq, .4 * Q)


class MFTrainingTests(unittest.TestCase):
    def test_row_major_epoch_matches_independent_simultaneous_update(self):
        R, lam, lr = np.array([[1., 1.], [0., 2.], [0., 0.]]), .3, .05
        rng = np.random.default_rng(7)
        expected_p, expected_q = rng.normal(0, .1, (3, 2)), rng.normal(0, .1, (2, 2))
        du, di = (R > 0).sum(axis=1), (R > 0).sum(axis=0)
        for i in range(3):
            for j in range(2):
                if R[i, j] == 0:
                    continue
                old_p, old_q = expected_p[i].copy(), expected_q[j].copy()
                error = R[i, j] - sum(old_p * old_q)
                expected_p[i] = old_p + lr * (error * old_q - lam * old_p / du[i])
                expected_q[j] = old_q + lr * (error * old_p - lam * old_q / di[j])
        expected_p[du == 0] *= 1 - lr * lam
        model = RC.MF(k=2, epochs=1, seed=7, lr=lr, lam=lam).fit(R)
        np.testing.assert_allclose(model.P_, expected_p, atol=1e-15)
        np.testing.assert_allclose(model.Q_, expected_q, atol=1e-15)

    def test_zero_degree_rows_and_columns_only_receive_l2_updates(self):
        R = np.zeros((2, 3))
        rng = np.random.default_rng(42)
        initial_p, initial_q = rng.normal(0, .1, (2, 2)), rng.normal(0, .1, (3, 2))
        model = RC.MF(k=2, epochs=3, lr=.1, lam=.5, record_history=True).fit(R)
        np.testing.assert_allclose(model.P_, initial_p * .95**3)
        np.testing.assert_allclose(model.Q_, initial_q * .95**3)
        self.assertTrue(all(row['reconstruction'] == 0. for row in model.history_))
        unchanged = RC.MF(k=2, epochs=3, lam=0.).fit(R)
        np.testing.assert_array_equal(unchanged.P_, initial_p)
        np.testing.assert_array_equal(unchanged.Q_, initial_q)

    def test_history_reproduces_every_epoch_without_changing_model(self):
        R = np.array([[1., 0.], [1., 1.]])
        model = RC.MF(k=2, epochs=5, record_history=True).fit(R)
        plain = RC.MF(k=2, epochs=5).fit(R)
        np.testing.assert_array_equal(model.P_, plain.P_)
        np.testing.assert_array_equal(model.Q_, plain.Q_)
        self.assertEqual(plain.history_, [])
        self.assertEqual(len(model.history_), 6)
        for epoch in range(1, 6):
            prefix = RC.MF(k=2, epochs=epoch).fit(R)
            values = RC.mf_loss_gradient(R, prefix.P_, prefix.Q_, .05)
            row = model.history_[epoch]
            self.assertEqual(row['epoch'], epoch)
            self.assertEqual(row['objective'], values[0])
            self.assertEqual(row['user_gradient_l2'], float(np.linalg.norm(values[3])))
            self.assertEqual(row['item_gradient_l2'], float(np.linalg.norm(values[4])))
        self.assertEqual(model.n_iter_, 5)
        self.assertEqual(model.optimizer_version_, RC.MF_OPTIMIZER_VERSION)

    def test_moderate_step_decreases_fixed_toy_objective_without_early_stopping(self):
        model = RC.MF(k=2, epochs=30, lr=.01, lam=.01, record_history=True).fit([[1., 1.], [1., 0.]])
        losses = [row['objective'] for row in model.history_]
        self.assertTrue(all(right < left for left, right in zip(losses, losses[1:])))
        self.assertEqual(model.n_iter_, 30)

    def test_reproducible_refit_preserves_inputs_and_global_random_state(self):
        R = np.array([[1., 0.], [1., 1.]])
        before = R.copy()
        np.random.seed(9)
        expected = np.random.random(4)
        np.random.seed(9)
        model = RC.MF(k=2, epochs=3).fit(R)
        np.testing.assert_array_equal(np.random.random(4), expected)
        p, q = model.P_.copy(), model.Q_.copy()
        model.fit(R)
        np.testing.assert_array_equal(model.P_, p)
        np.testing.assert_array_equal(model.Q_, q)
        np.testing.assert_array_equal(R, before)

    def test_score_requires_fit_and_shape_but_does_not_use_input_values(self):
        with self.assertRaises(ValueError):
            RC.MF().score([[1.]])
        model = RC.MF(k=2, epochs=2).fit([[1., 0.], [1., 1.]])
        scores = model.score(np.zeros((2, 2)))
        np.testing.assert_array_equal(scores, model.P_ @ model.Q_.T)
        np.testing.assert_array_equal(scores, model.score(np.ones((2, 2))))
        for R in ([[1.]], [[np.nan, 0.], [0., 0.]], [['1']], [[-1., 0.], [0., 0.]]):
            with self.subTest(R=R), self.assertRaises(ValueError):
                model.score(R)

    def test_invalid_hyperparameters_are_rejected_at_init_and_refit(self):
        cases = {'k': (0, -1, True, 1., '2'), 'epochs': (0, -1, True, 1.),
                 'seed': (-1, True, 1., None), 'lr': (0, -1, True, np.nan, np.inf, '1'),
                 'lam': (-1, True, np.nan, np.inf, '1'), 'record_history': (1, None, 'yes')}
        for name, values in cases.items():
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    RC.MF(**{name: value})
        model = RC.MF(k=1, epochs=1).fit([[1.]])
        model.lr = 0
        with self.assertRaises(ValueError):
            model.fit([[1.]])

    def test_invalid_matrix_and_factor_inputs_are_rejected(self):
        for R in ([], [1, 2], [[], []], [[1], [2, 3]], [[True]], [['1']], [[1j]],
                  [[np.nan]], [[np.inf]], [[-1.]]):
            with self.subTest(R=R), self.assertRaises(ValueError):
                RC.MF().fit(R)
        for P, Q in (([[1.], [2.]], [[1.]]), ([[1., 2.]], [[1.]]), ([1.], [[1.]]),
                     ([[np.nan]], [[1.]]), ([[1.]], [['1']])):
            with self.subTest(P=P, Q=Q), self.assertRaises(ValueError):
                RC.mf_loss_gradient([[1.]], P, Q)

    def test_numerical_failure_preserves_previously_fitted_state(self):
        model = RC.MF(k=1, epochs=2, record_history=True).fit([[1.]])
        before = model.P_.copy(), model.Q_.copy(), deepcopy(model.history_), model.n_iter_
        with self.assertRaises(FloatingPointError):
            model.fit([[1e308]])
        np.testing.assert_array_equal(model.P_, before[0])
        np.testing.assert_array_equal(model.Q_, before[1])
        self.assertEqual(model.history_, before[2])
        self.assertEqual(model.n_iter_, before[3])
        model.P_[0, 0] = model.Q_[0, 0] = 1e308
        with self.assertRaises(FloatingPointError):
            model.score([[1.]])


class MFReportTests(unittest.TestCase):
    def test_report_reproduces_and_final_gradient_matches_final_factors(self):
        report = mf_report.analyze_mf_optimizer(ROOT / 'data')
        self.assertTrue(report['ok'])
        snapshot = json.loads((ROOT / 'reports/mf_optimizer.json').read_text(encoding='utf-8'))
        # SocialMF now shares recommend.py; retain the original MF snapshot and
        # verify all numeric/protocol fields, allowing only that file's hash to change.
        current, archived = deepcopy(report), deepcopy(snapshot)
        for value in (current, archived):
            fingerprint = value['analysis']['implementation_sha256'].pop('recommend.py')
            self.assertRegex(fingerprint, r'^[0-9a-f]{64}$')
        self.assertEqual(current, archived)
        self.assertEqual(mf_report.mf_optimizer_markdown(report),
                         (ROOT / 'reports/mf_optimizer.md').read_text(encoding='utf-8'))
        analysis = report['analysis']
        data = load_all(ROOT / 'data')
        R = build_matrix(data['inter'], len(data['users']), len(data['items']))
        training, heldout = _leave_out(R, seed=42)
        model = RC.MF(**mf_report.CONFIG).fit(training)
        loss = reference_loss(training, model.P_, model.Q_, mf_report.CONFIG['lam'])
        self.assertAlmostEqual(analysis['final']['objective'], loss, places=10)
        self.assertEqual(analysis['split']['overlapping_pairs'], 0)
        self.assertEqual(analysis['split']['training_pairs'] + analysis['split']['heldout_pairs'], int((R > 0).sum()))
        self.assertEqual(len(analysis['history']), 41)
        self.assertEqual(analysis['history'][-1]['objective'], analysis['final']['objective'])

    def test_report_never_fits_holdout_or_calls_scoring_and_ranking(self):
        data = load_all(ROOT / 'data')
        R = build_matrix(data['inter'], len(data['users']), len(data['items']))
        training, heldout = _leave_out(R, seed=42)
        real_fit, observed = RC.MF.fit, []
        def fit(model, R):
            observed.append(R.copy())
            return real_fit(model, R)
        with patch.object(RC.MF, 'fit', new=fit), \
                patch.object(RC.MF, 'score', side_effect=AssertionError('No score')), \
                patch.object(RC, 'precision_at_k', side_effect=AssertionError('No rank')), \
                patch.object(RC, 'cold_start_users', side_effect=AssertionError('No cold evaluation')):
            report = mf_report.analyze_mf_optimizer(ROOT / 'data')
        self.assertTrue(report['ok'])
        self.assertEqual(len(observed), 1)
        np.testing.assert_array_equal(observed[0], training)
        self.assertEqual(int((observed[0][heldout > 0] != 0).sum()), 0)

    def test_quality_or_training_failure_has_no_partial_analysis(self):
        with patch.object(mf_report, 'check_data', return_value={'ok': False, 'status': 'fail'}), \
                patch.object(mf_report, 'load_all') as load:
            report = mf_report.analyze_mf_optimizer(ROOT / 'data')
        load.assert_not_called()
        with patch.object(RC.MF, 'fit', side_effect=FloatingPointError):
            report = mf_report.analyze_mf_optimizer(ROOT / 'data')
        self.assertFalse(report['ok'])
        self.assertIsNone(report['analysis'])
        self.assertIn('未完整完成', mf_report.mf_optimizer_markdown(report))

    def test_cli_exports_readonly_and_rejects_source_outputs(self):
        protected = list((ROOT / 'data').glob('*.csv')) + [ROOT / 'reports' / name for name in (
            'recommend.json', 'recommend.md', 'teacher_reference/recommend.json',
            'cluster_grid.json', 'cluster_profiles.json', 'classification_grid.json')]
        before = [p.read_bytes() for p in protected]
        with tempfile.TemporaryDirectory() as directory:
            output, markdown = Path(directory) / 'mf.json', Path(directory) / 'mf.md'
            command = [sys.executable, str(ROOT / 'scripts/analyze_mf.py'), '--data-dir', str(ROOT / 'data')]
            result = subprocess.run([*command, '--output', str(output), '--markdown-output', str(markdown)],
                                    cwd=directory, capture_output=True, text=True, encoding='utf-8', timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report, json.loads(output.read_text(encoding='utf-8')))
            self.assertEqual(markdown.read_text(encoding='utf-8'), mf_report.mf_optimizer_markdown(report))
            result = subprocess.run([*command, '--output', str(ROOT / 'data/texts.csv')],
                                    cwd=directory, capture_output=True, text=True, encoding='utf-8', timeout=15)
            self.assertEqual(result.returncode, 2)
        self.assertEqual(before, [p.read_bytes() for p in protected])


if __name__ == '__main__':
    unittest.main()
