"""Independent scalar and finite-difference checks for the social objective."""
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
from ml import social_mf_report as SR
from ml.data import build_matrix, load_all
from ml.train import _leave_out


ROOT = Path(__file__).resolve().parents[1]


def scalar_objective(R, P, Q, W, lam, alpha):
    observed = sum((sum(P[i, h] * Q[j, h] for h in range(P.shape[1])) - R[i, j]) ** 2
                   for i in range(len(R)) for j in range(R.shape[1]) if R[i, j] > 0)
    l2 = sum(v*v for v in P.ravel()) + sum(v*v for v in Q.ravel())
    # Ordered input weights: no symmetrization/Laplacian helper from production.
    social = sum(W[i, j] * sum((P[i, h] - P[j, h])**2 for h in range(P.shape[1]))
                 for i in range(len(P)) for j in range(len(P)))
    return .5 * observed + .5 * lam * l2 + .25 * alpha * social


class SocialGradientTests(unittest.TestCase):
    def test_hand_calculated_two_users_move_together_simultaneously(self):
        rng = Mock()
        rng.normal.side_effect = [np.array([[0.], [2.]]), np.array([[.7]])]
        W = np.array([[0., 1.], [1., 0.]])
        with patch.object(RC.np.random, 'default_rng', return_value=rng):
            model = RC.SocialMF(1, 1, .1, 0., .5, record_history=True).fit(np.zeros((2, 1)), W)
        np.testing.assert_allclose(model.P_, [[.1], [1.9]], atol=1e-15)
        np.testing.assert_array_equal(model.Q_, [[.7]])
        self.assertEqual(model.history_[0]['social'], 1.)
        self.assertAlmostEqual(model.history_[1]['social'], .81)

    def test_one_directed_edge_contributes_to_both_users_and_has_half_weight(self):
        R, P, Q, W = np.zeros((2, 1)), np.array([[0.], [2.]]), np.zeros((1, 1)), np.array([[0., 1.], [0., 0.]])
        result = RC.social_mf_loss_gradient(R, P, Q, W, lam=0., alpha=.5)
        self.assertEqual(result[3], .5)
        np.testing.assert_array_equal(result[4], [[-.5], [.5]])
        self.assertEqual(result[:4], RC.social_mf_loss_gradient(R, P, Q, W.T, lam=0., alpha=.5)[:4])

    def test_full_gradients_match_independent_ordered_scalar_objective(self):
        R = np.array([[1., 0.], [0., 2.], [0., 0.]])
        W = np.array([[9., .7, 0.], [.2, 0., .4], [.8, 0., 0.]])
        rng = np.random.default_rng(7)
        for lam, alpha in ((0., 0.), (.2, 0.), (0., .6), (.2, .6)):
            P, Q = rng.normal(size=(3, 2)), rng.normal(size=(2, 2))
            total, data, penalty, social, dp, dq = RC.social_mf_loss_gradient(R, P, Q, W, lam, alpha)
            self.assertAlmostEqual(total, scalar_objective(R, P, Q, W, lam, alpha), places=12)
            self.assertAlmostEqual(total, data+penalty+social)
            for values, gradient in ((P, dp), (Q, dq)):
                for index in np.ndindex(values.shape):
                    old = values[index]
                    values[index] = old + 1e-6
                    plus = scalar_objective(R, P, Q, W, lam, alpha)
                    values[index] = old - 1e-6
                    minus = scalar_objective(R, P, Q, W, lam, alpha)
                    values[index] = old
                    self.assertAlmostEqual(gradient[index], (plus-minus)/2e-6, places=7)

    def test_social_gradient_conserves_centroid_and_is_permutation_equivariant(self):
        rng = np.random.default_rng(9)
        P, W = rng.normal(size=(4, 3)), rng.random((4, 4))
        loss, gradient = RC._social_loss_gradient(P, RC._social_graph(W, 4), .6)
        np.testing.assert_allclose(gradient.sum(axis=0), 0., atol=1e-15)
        permutation = [2, 0, 3, 1]
        permuted_loss, permuted_gradient = RC._social_loss_gradient(
            P[permutation], RC._social_graph(W[np.ix_(permutation, permutation)], 4), .6)
        self.assertAlmostEqual(permuted_loss, loss)
        np.testing.assert_allclose(permuted_gradient, gradient[permutation], atol=1e-15)

    def test_diagonal_is_ignored_and_isolated_user_has_no_social_gradient(self):
        P = np.array([[.2, .1], [.5, -.1], [4., 8.]])
        W = np.array([[5., .3, 0.], [.3, 9., 0.], [0., 0., 7.]])
        original = W.copy()
        loss, gradient = RC._social_loss_gradient(P, RC._social_graph(W, 3), .6)
        np.testing.assert_array_equal(gradient[2], [0., 0.])
        np.testing.assert_array_equal(W, original)
        np.fill_diagonal(W, 0.)
        no_diagonal = RC._social_loss_gradient(P, RC._social_graph(W, 3), .6)
        self.assertEqual(no_diagonal[0], loss)
        np.testing.assert_array_equal(no_diagonal[1], gradient)

    def test_edge_and_alpha_scaling_are_linear_without_degree_normalization(self):
        P, W = np.array([[0.], [2.], [1.]]), np.array([[0., 1., 0.], [1., 0., .2], [0., .2, 0.]])
        loss, grad = RC._social_loss_gradient(P, RC._social_graph(W, 3), .6)
        for weights, alpha in ((2*W, .6), (W, 1.2)):
            scaled = RC._social_loss_gradient(P, RC._social_graph(weights, 3), alpha)
            self.assertAlmostEqual(scaled[0], 2*loss)
            np.testing.assert_allclose(scaled[1], 2*grad)


class SocialTrainingTests(unittest.TestCase):
    def test_alpha_zero_and_empty_or_diagonal_graphs_exactly_reproduce_mf(self):
        R = np.array([[1., 0.], [1., 1.], [0., 0.]])
        config = {'k': 3, 'epochs': 4, 'seed': 7, 'lr': .02, 'lam': .3}
        mf = RC.MF(**config, record_history=True).fit(R)
        for W, alpha in ((np.ones((3, 3)), 0.), (np.zeros((3, 3)), .6), (np.eye(3), .6)):
            social = RC.SocialMF(**config, alpha=alpha, record_history=True).fit(R, W)
            np.testing.assert_array_equal(social.P_, mf.P_)
            np.testing.assert_array_equal(social.Q_, mf.Q_)
            self.assertEqual([{k:v for k,v in row.items() if k != 'social'} for row in social.history_], mf.history_)
            self.assertTrue(all(row['social'] == 0. for row in social.history_))

    def test_one_epoch_matches_independent_pair_updates_then_all_user_social_step(self):
        R = np.array([[1., 2.], [0., 1.], [0., 0.]])
        W = np.array([[0., .7, .2], [.1, 0., 0.], [0., 0., 0.]])
        rng = np.random.default_rng(4)
        P, Q = rng.normal(0, .1, (3, 2)), rng.normal(0, .1, (2, 2))
        du, di = (R>0).sum(axis=1), (R>0).sum(axis=0)
        for i in range(3):
            for j in range(2):
                if not R[i, j]:
                    continue
                p, q = P[i].copy(), Q[j].copy()
                error = R[i, j] - sum(p*q)
                P[i] = p + .03*(error*q - .2*p/du[i])
                Q[j] = q + .03*(error*p - .2*q/di[j])
        P[du==0] *= 1-.03*.2
        before = P.copy()
        for i in range(3):
            for j in range(3):
                P[i] -= .03*.6*.5*(W[i,j]+W[j,i])*(before[i]-before[j])
        actual = RC.SocialMF(2, 1, .03, .2, .6, 4).fit(R, W)
        np.testing.assert_allclose(actual.P_, P, atol=1e-15)
        np.testing.assert_allclose(actual.Q_, Q, atol=1e-15)

    def test_social_only_updates_are_simultaneous_and_user_order_equivariant(self):
        P, Q = np.array([[0.], [2.], [5.]]), np.array([[.7]])
        W = np.array([[0., 1., .2], [0., 0., 3.], [0., 0., 0.]])
        def fit(p, w):
            rng = Mock()
            rng.normal.side_effect = [p.copy(), Q.copy()]
            with patch.object(RC.np.random, 'default_rng', return_value=rng):
                return RC.SocialMF(1, 2, .1, 0., .5).fit(np.zeros((3, 1)), w)
        normal = fit(P, W)
        order = [2, 0, 1]
        permuted = fit(P[order], W[np.ix_(order, order)])
        np.testing.assert_allclose(permuted.P_, normal.P_[order], atol=1e-15)

    def test_zero_interaction_neighbor_can_receive_signal_but_isolated_user_cannot(self):
        initial = np.array([[0.], [2.], [7.]])
        rng = Mock()
        rng.normal.side_effect = [initial.copy(), np.array([[0.]])]
        with patch.object(RC.np.random, 'default_rng', return_value=rng):
            model = RC.SocialMF(1, 1, .1, 0., .5).fit(
                [[1.], [0.], [0.]], [[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]])
        np.testing.assert_allclose(model.P_, [[.1], [1.9], [7.]], atol=1e-15)

    def test_history_records_complete_objective_and_does_not_change_factors(self):
        R, W = np.array([[1., 0.], [1., 1.]]), np.array([[0., .4], [.7, 0.]])
        model = RC.SocialMF(k=2, epochs=4, record_history=True).fit(R, W)
        plain = RC.SocialMF(k=2, epochs=4).fit(R, W)
        np.testing.assert_array_equal(model.P_, plain.P_)
        np.testing.assert_array_equal(model.Q_, plain.Q_)
        self.assertEqual(plain.history_, [])
        self.assertEqual(model.n_iter_, 4)
        self.assertEqual(model.optimizer_version_, RC.SOCIAL_MF_OPTIMIZER_VERSION)
        self.assertEqual(len(model.history_), 5)
        for epoch in range(1, 5):
            prefix = RC.SocialMF(k=2, epochs=epoch).fit(R, W)
            values = RC.social_mf_loss_gradient(R, prefix.P_, prefix.Q_, W)
            row = model.history_[epoch]
            self.assertEqual(row['epoch'], epoch)
            self.assertEqual(row['objective'], values[0])
            self.assertEqual(row['social'], values[3])
            self.assertEqual(row['user_gradient_l2'], float(np.linalg.norm(values[4])))
            self.assertEqual(row['item_gradient_l2'], float(np.linalg.norm(values[5])))

    def test_inputs_global_rng_and_refit_reproducibility_are_preserved(self):
        R, W = np.array([[1.], [0.]]), np.array([[0., 1.], [.2, 0.]])
        before = R.copy(), W.copy()
        np.random.seed(21)
        expected = np.random.random(3)
        np.random.seed(21)
        model = RC.SocialMF(k=2, epochs=2).fit(R, W)
        np.testing.assert_array_equal(np.random.random(3), expected)
        p, q = model.P_.copy(), model.Q_.copy()
        model.fit(R, W)
        np.testing.assert_array_equal(model.P_, p)
        np.testing.assert_array_equal(model.Q_, q)
        np.testing.assert_array_equal(R, before[0])
        np.testing.assert_array_equal(W, before[1])

    def test_invalid_parameters_matrices_and_mutated_refit_are_rejected(self):
        for config in ({'alpha': -1}, {'alpha': np.nan}, {'alpha': np.inf}, {'alpha': True},
                       {'alpha': '1'}, {'k': 0}, {'epochs': 0}, {'lr': 0}, {'lam': -1},
                       {'seed': True}, {'record_history': 1}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                RC.SocialMF(**config)
        for W in ([1], [[0.]], [[0., -1.], [0., 0.]], [[0., np.inf], [0., 0.]],
                  [[True, False], [False, True]], [['0', '1'], ['1', '0']], [[0j, 1], [0, 0]]):
            with self.subTest(W=W), self.assertRaises(ValueError):
                RC.SocialMF().fit([[1.], [0.]], W)
        model = RC.SocialMF(k=1, epochs=1).fit([[1.]], [[0.]])
        model.alpha = -1
        with self.assertRaises(ValueError):
            model.fit([[1.]], [[0.]])
        with self.assertRaises(ValueError):
            RC.social_mf_loss_gradient([[1.]], [[1.]], [[1.]], [[0.]], alpha=-1)
        with self.assertRaises(ValueError):
            RC.SocialMF().fit([[-1.]], [[0.]])

    def test_failure_preserves_previous_fit_and_score_contract(self):
        model = RC.SocialMF(k=1, epochs=2, record_history=True).fit([[1.], [0.]], [[0., 1.], [1., 0.]])
        previous = model.P_.copy(), model.Q_.copy(), deepcopy(model.history_), model.n_iter_
        model.alpha = 1e308
        with self.assertRaises(FloatingPointError):
            model.fit([[1.], [0.]], [[0., 1e308], [1e308, 0.]])
        np.testing.assert_array_equal(model.P_, previous[0])
        np.testing.assert_array_equal(model.Q_, previous[1])
        self.assertEqual(model.history_, previous[2])
        self.assertEqual(model.n_iter_, previous[3])
        np.testing.assert_array_equal(model.score([[0.], [0.]]), model.P_ @ model.Q_.T)
        with self.assertRaises(ValueError):
            RC.SocialMF().score([[0.]])
        with self.assertRaises(ValueError):
            model.score([[0.]])
        model.P_[0, 0] = model.Q_[0, 0] = 1e308
        with self.assertRaises(FloatingPointError):
            model.score([[0.], [0.]])


class SocialReportTests(unittest.TestCase):
    def test_report_reproduces_with_complete_logs_and_independent_final_objective(self):
        report = SR.analyze_social_mf(ROOT / 'data')
        self.assertTrue(report['ok'], report)
        snapshot = json.loads((ROOT/'reports/social_mf_optimizer.json').read_text(encoding='utf-8'))
        # Ranking wrappers share recommend.py; preserve the old training snapshot
        # and compare every numeric/protocol field except this whole-file hash.
        current, archived = deepcopy(report), deepcopy(snapshot)
        for value in (current, archived):
            self.assertRegex(value['analysis']['implementation_sha256'].pop('recommend.py'), r'^[0-9a-f]{64}$')
        self.assertEqual(current, archived)
        self.assertEqual(SR.social_mf_markdown(report), (ROOT/'reports/social_mf_optimizer.md').read_text(encoding='utf-8'))
        a = report['analysis']
        self.assertTrue(a['alpha_zero_exact_mf_factors'])
        self.assertEqual(a['split']['overlapping_pairs'], 0)
        self.assertEqual(a['split']['training_pairs'] + a['split']['heldout_pairs'], 5290)
        data = load_all(ROOT/'data')
        R, _ = _leave_out(build_matrix(data['inter'], len(data['users']), len(data['items'])))
        W = np.zeros((len(R), len(R)), dtype=np.float32)
        for row in data['social']:
            i, j = int(row['src'][1:])-1, int(row['dst'][1:])-1
            W[i, j] = W[j, i] = float(row['weight'])
        model = RC.SocialMF(**SR.CONFIG, alpha=SR.ALPHA).fit(R, W)
        self.assertAlmostEqual(a['runs'][2]['final']['objective'],
                               scalar_objective(R, model.P_, model.Q_, W, .05, .6), places=9)
        self.assertEqual(a['graph']['unordered_edges'], int(np.count_nonzero(np.triu(W, 1))))
        for run in a['runs']:
            self.assertEqual(len(run['history']), 41)
            self.assertEqual(run['history'][-1]['objective'], run['final']['objective'])

    def test_fits_receive_only_training_and_graph_from_csv_without_any_scoring(self):
        real_mf, real_social, observed = RC.MF.fit, RC.SocialMF.fit, []
        def mf_fit(model, R):
            observed.append(R.copy())
            return real_mf(model, R)
        def social_fit(model, R, W):
            observed.append(R.copy())
            return real_social(model, R, W)
        with patch.object(SR.MF, 'fit', new=mf_fit), patch.object(SR.SocialMF, 'fit', new=social_fit), \
                patch.object(RC.MF, 'score', side_effect=AssertionError('No scoring')), \
                patch.object(RC, 'precision_at_k', side_effect=AssertionError('No ranking')), \
                patch.object(RC, 'cold_start_users', side_effect=AssertionError('No evaluation')):
            report = SR.analyze_social_mf(ROOT/'data')
        self.assertTrue(report['ok'])
        data = load_all(ROOT/'data')
        training, heldout = _leave_out(build_matrix(data['inter'], len(data['users']), len(data['items'])))
        self.assertEqual(len(observed), 3)
        for R in observed:
            np.testing.assert_array_equal(R, training)
            self.assertFalse(np.any(R[heldout > 0]))

    def test_failures_do_not_publish_partial_runs(self):
        with patch.object(SR, 'check_data', return_value={'ok': False, 'status': 'fail'}), \
                patch.object(SR, 'load_all') as load:
            report = SR.analyze_social_mf(ROOT/'data')
        load.assert_not_called()
        self.assertIsNone(report['analysis'])
        # Complete baseline/zero runs, then fail the active social run.
        real_fit = RC.SocialMF.fit
        def fail_active(model, R, W):
            if model.alpha:
                raise FloatingPointError
            return real_fit(model, R, W)
        with patch.object(RC.SocialMF, 'fit', new=fail_active):
            report = SR.analyze_social_mf(ROOT/'data')
        self.assertFalse(report['ok'])
        self.assertIsNone(report['analysis'])
        self.assertIn('未完整完成', SR.social_mf_markdown(report))

    def test_cli_preserves_sources_old_reports_and_protects_source_outputs(self):
        protected = list((ROOT/'data').glob('*.csv')) + [ROOT/'reports'/name for name in (
            'recommend.json', 'recommend.md', 'teacher_reference/recommend.json',
            'mf_optimizer.json', 'mf_optimizer.md', 'cluster_grid.json', 'classification_grid.json')]
        before = [p.read_bytes() for p in protected]
        with tempfile.TemporaryDirectory() as directory:
            output, markdown = Path(directory)/'social.json', Path(directory)/'social.md'
            command = [sys.executable, str(ROOT/'scripts/analyze_social_mf.py'), '--data-dir', str(ROOT/'data')]
            result = subprocess.run([*command, '--output', str(output), '--markdown-output', str(markdown)],
                                    cwd=directory, capture_output=True, text=True, encoding='utf-8', timeout=45)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report, json.loads(output.read_text(encoding='utf-8')))
            self.assertEqual(markdown.read_text(encoding='utf-8'), SR.social_mf_markdown(report))
            for flag in ('--output', '--markdown-output'):
                result = subprocess.run([*command, flag, str(ROOT/'data/social.csv')],
                                        cwd=directory, capture_output=True, text=True, encoding='utf-8', timeout=15)
                self.assertEqual(result.returncode, 2)
        self.assertEqual(before, [p.read_bytes() for p in protected])


if __name__ == '__main__':
    unittest.main()
