"""Hand-calculated silhouette/ARI, one-fit scoring and complete multi-seed logs."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ml import cluster
from ml import cluster_grid as grid
from ml.data import build_matrix, load_all


ROOT = Path(__file__).resolve().parents[1]


def small_matrix():
    return np.array([[i, j] for i in range(4) for j in range(3)], dtype=float)


class SilhouetteTests(unittest.TestCase):
    def test_hand_calculated_euclidean_distances_and_mean(self):
        scores = cluster.silhouette_samples([[0.], [2.], [10.], [12.]], [0, 0, 1, 1])
        np.testing.assert_allclose(scores, [9/11, 7/9, 7/9, 9/11])
        self.assertAlmostEqual(cluster.silhouette([[0.], [2.], [10.], [12.]], [0, 0, 1, 1]), 79/99)

    def test_singleton_and_zero_distance_conventions(self):
        np.testing.assert_allclose(cluster.silhouette_samples([[0.], [2.], [10.]], [0, 0, 1]), [.8, .75, 0])
        np.testing.assert_array_equal(cluster.silhouette_samples(np.zeros((4, 2)), [0, 0, 1, 1]), np.zeros(4))

    def test_arbitrary_integer_labels_list_inputs_and_no_mutation(self):
        X, labels = np.array([[0.], [2.], [10.], [12.]]), np.array([-7, -7, 42, 42])
        before = X.copy(), labels.copy()
        self.assertAlmostEqual(cluster.silhouette(X, labels), 79/99)
        np.testing.assert_array_equal(X, before[0])
        np.testing.assert_array_equal(labels, before[1])

    def test_undefined_partitions_and_invalid_labels_raise_instead_of_fake_zero(self):
        X = np.arange(4.)[:, None]
        for labels in ([0, 0, 0, 0], [0, 1, 2, 3], [0, 1], [[0], [0], [1], [1]],
                       [0., 0., 1., 1.], [True, True, False, False], ['a', 'a', 'b', 'b'],
                       [0, 0, 1, np.nan]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                cluster.silhouette(X, labels)

    def test_invalid_or_unrepresentable_features_fail(self):
        for X in ([[np.nan], [0], [1]], [[np.inf], [0], [1]], [0, 1, 2]):
            with self.assertRaises(ValueError):
                cluster.silhouette(X, [0, 0, 1])
        with self.assertRaises(FloatingPointError):
            cluster.silhouette([[1e308], [-1e308], [0]], [0, 0, 1])

    def test_choose_k_uses_one_fitted_partition_and_its_inertia(self):
        X = [[0.], [2.], [10.], [12.]]
        labels = np.array([0, 0, 1, 1])
        with patch.object(cluster, 'kmeans', return_value=(labels, np.array([[1.], [11.]]), 4.)) as fit:
            rows = cluster.choose_k(X, ks=(2,), seed=7)
        self.assertEqual(fit.call_count, 1)
        self.assertEqual(rows[0][0], 2)
        self.assertAlmostEqual(rows[0][1], 79/99)
        self.assertEqual(rows[0][2], 4.)

    def test_choose_k_prevalidates_entire_grid_and_rejects_degenerate_output(self):
        for ks in ((), (1,), (4,), (2, 2), (2, 99), (True,), (2.,)):
            with self.subTest(ks=ks), patch.object(cluster, 'kmeans') as fit, self.assertRaises(ValueError):
                cluster.choose_k([[0.], [1.], [2.], [3.]], ks=ks)
            fit.assert_not_called()
        with self.assertRaises(ValueError):
            cluster.choose_k(np.zeros((4, 1)), ks=(2,))


class StabilityTests(unittest.TestCase):
    def test_hand_calculated_crossed_partitions_have_negative_half_ari(self):
        self.assertAlmostEqual(cluster.adjusted_rand_index([0, 0, 1, 1], [0, 1, 0, 1]), -.5)

    def test_ari_is_symmetric_and_ignores_label_names(self):
        a, b = [0, 0, 1, 1, 2, 2], [8, 8, -7, -7, 42, 42]
        self.assertEqual(cluster.adjusted_rand_index(a, b), 1.)
        self.assertEqual(cluster.adjusted_rand_index(a, b), cluster.adjusted_rand_index(b, a))
        self.assertEqual(cluster.adjusted_rand_index([0, 0, 0, 0], [0, 1, 2, 3]), 0.)

    def test_identical_trivial_partitions_score_one(self):
        for a, b in (([0], [9]), ([0, 0, 0], [8, 8, 8]), ([0, 1, 2], [9, 7, 5])):
            self.assertEqual(cluster.adjusted_rand_index(a, b), 1.)

    def test_invalid_ari_labels_are_rejected(self):
        for a, b in (([], []), ([0], []), ([0.], [0]), ([0], [True]), ([[0]], [[0]])):
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                cluster.adjusted_rand_index(a, b)


class HistoryTests(unittest.TestCase):
    def test_hand_calculated_history_covers_initial_and_all_updates(self):
        X = [[0.], [0.], [0.], [0.], [10.], [20.]]
        labels, centers, inertia, info = cluster.kmeans(X, 3, return_info=True, record_history=True)
        self.assertEqual(info['history'], [
            {'iteration': 0, 'inertia': 100., 'effective_k': 2, 'repairs': 0},
            {'iteration': 1, 'inertia': 25., 'effective_k': 3, 'repairs': 1},
            {'iteration': 2, 'inertia': 0., 'effective_k': 3, 'repairs': 0}])
        self.assertEqual(info['history'][-1]['inertia'], inertia)
        self.assertEqual(len(info['history']), info['n_iter'] + 1)

    def test_history_does_not_change_model_or_stopping(self):
        X = small_matrix()
        a = cluster.kmeans(X, 3, return_info=True)
        b = cluster.kmeans(X, 3, return_info=True, record_history=True)
        for left, right in zip(a[:3], b[:3]):
            np.testing.assert_array_equal(left, right)
        self.assertEqual(a[3], {key: value for key, value in b[3].items() if key != 'history'})
        values = [row['inertia'] for row in b[3]['history']]
        self.assertTrue(all(left + 1e-12 >= right for left, right in zip(values, values[1:])))

    def test_history_requires_explicit_diagnostic_output(self):
        for flags in ({'record_history': True}, {'record_history': 1, 'return_info': True},
                      {'record_history': None, 'return_info': True}):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                cluster.kmeans([[0.]], 1, **flags)


class MultiSeedTests(unittest.TestCase):
    def test_all_eight_fits_are_scored_once_and_stability_uses_each_seed(self):
        X = small_matrix()
        with patch.object(cluster, 'kmeans', wraps=cluster.kmeans) as fit, \
                patch.object(cluster, 'silhouette', wraps=cluster.silhouette) as score:
            result = grid.evaluate_cluster_grid(X, ks=(2, 3), seeds=(0, 7))
        self.assertEqual(fit.call_count, 8)
        self.assertEqual(score.call_count, 8)
        self.assertEqual(result['run_count'], 8)
        for row, score_call in zip(result['results'], score.call_args_list):
            np.testing.assert_array_equal(row['labels'], score_call.args[1])
            self.assertAlmostEqual(row['silhouette'], cluster.silhouette(X, row['labels']))
            centers, labels = np.array(row['centers']), np.array(row['labels'])
            self.assertAlmostEqual(row['inertia'], float(((X - centers[labels]) ** 2).sum()))
        for group in result['groups']:
            runs = [row for row in result['results'] if row['group_id'] == group['group_id']]
            self.assertAlmostEqual(group['silhouette']['mean'], np.mean([row['silhouette'] for row in runs]))
            self.assertAlmostEqual(group['silhouette']['std_population'], np.std([row['silhouette'] for row in runs]))
            self.assertEqual(len(group['stability']['pairs']), 1)

    def test_declared_selection_uses_mean_std_k_then_initialization(self):
        scores = [.5, 1., .75, .75, .75, .75, .75, .75]
        with patch.object(cluster, 'silhouette', side_effect=scores):
            result = grid.evaluate_cluster_grid(small_matrix(), ks=(2, 3), seeds=(0, 7))
        self.assertEqual(result['selection']['selected_group_id'], 'g003')
        selected_runs = [row for row in result['results'] if row['group_id'] == 'g003']
        representative = min(selected_runs, key=lambda row: row['inertia'])
        self.assertEqual(result['selection']['representative_run_id'], representative['run_id'])
        with patch.object(cluster, 'silhouette', return_value=.5):
            result = grid.evaluate_cluster_grid(small_matrix(), ks=(2,), seeds=(0, 7))
        self.assertEqual(result['selection']['selected_group_id'], 'g001')

    def test_degenerate_runs_are_retained_with_null_silhouette_and_no_selection(self):
        result = grid.evaluate_cluster_grid(np.zeros((5, 1)), ks=(2, 3), seeds=(0, 7))
        self.assertEqual(result['run_count'], 8)
        self.assertIsNone(result['selection']['selected_group_id'])
        self.assertIsNone(result['selection']['representative_run_id'])
        for row in result['results']:
            self.assertIsNone(row['silhouette'])
            self.assertFalse(row['eligible'])
            self.assertIn('undefined_silhouette', row['ineligible_reasons'])
        for group in result['groups']:
            self.assertIsNone(group['silhouette'])
            self.assertFalse(group['eligible'])
            self.assertEqual(group['stability']['summary']['mean'], 1.)

    def test_nonconverged_seed_remains_in_summary_and_blocks_group_selection(self):
        result = grid.evaluate_cluster_grid([[0.], [0.], [0.], [0.], [10.], [20.]],
                                            ks=(3,), seeds=(42,), initializations=('random',), iters=1)
        self.assertEqual(result['run_count'], 1)
        row = result['results'][0]
        self.assertIsNotNone(row['silhouette'])
        self.assertIn('iteration_limit', row['ineligible_reasons'])
        self.assertIsNotNone(result['groups'][0]['silhouette'])
        self.assertIsNone(result['groups'][0]['stability']['summary'])
        self.assertIsNone(result['selection']['selected_group_id'])

    def test_grid_is_validated_before_any_fit(self):
        for values in ({'ks': ()}, {'ks': (1,)}, {'ks': (2, 99)}, {'ks': (2, 2)},
                       {'seeds': ()}, {'seeds': (0, -1)}, {'seeds': (0, 0)},
                       {'initializations': ('other',)}, {'initializations': ('random', 'random')},
                       {'iters': 0}):
            with self.subTest(values=values), patch.object(cluster, 'kmeans') as fit, self.assertRaises(ValueError):
                grid.evaluate_cluster_grid(small_matrix(), **values)
            fit.assert_not_called()

    def test_invalid_or_numerically_failed_run_invalidates_whole_report(self):
        invalid = (np.array([0]), np.array([[0.]]), 0., {})
        for behavior in ({'return_value': invalid}, {'side_effect': FloatingPointError}):
            with self.subTest(behavior=behavior), patch.object(cluster, 'kmeans', **behavior):
                report = grid.analyze_cluster_grid(ROOT / 'data')
            self.assertFalse(report['ok'])
            self.assertIsNone(report['analysis'])
            self.assertIn('未完整完成', grid.cluster_grid_markdown(report))


class GridReportTests(unittest.TestCase):
    def test_full_report_reproduces_with_complete_predeclared_candidates_and_logs(self):
        report = grid.analyze_cluster_grid(ROOT / 'data')
        self.assertTrue(report['ok'])
        self.assertEqual(report, json.loads((ROOT / 'reports/cluster_grid.json').read_text(encoding='utf-8')))
        self.assertEqual(grid.cluster_grid_markdown(report),
                         (ROOT / 'reports/cluster_grid.md').read_text(encoding='utf-8'))
        analysis = report['analysis']
        self.assertEqual(analysis['run_count'], 60)
        self.assertEqual(len(analysis['groups']), 12)
        expected = [(init, k, seed) for init in grid.INITIALIZATIONS for k in grid.KS for seed in grid.SEEDS]
        self.assertEqual([(row['init'], row['k'], row['seed']) for row in analysis['results']], expected)
        data = load_all(ROOT / 'data')
        R = build_matrix(data['inter'], len(data['users']), len(data['items']))
        X = (R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)).astype(float)
        for row in analysis['results']:
            centers, labels = np.array(row['centers']), np.array(row['labels'])
            self.assertAlmostEqual(row['inertia'], float(((X - centers[labels]) ** 2).sum()))
            info = row['diagnostics']
            self.assertEqual(len(info['history']), info['n_iter'] + 1)
            self.assertEqual(info['history'][-1]['inertia'], row['inertia'])
        for group in analysis['groups']:
            self.assertEqual(len(group['stability']['pairs']), 10)

    def test_quality_failure_stops_before_grid(self):
        with patch.object(grid, 'check_data', return_value={'ok': False, 'status': 'fail'}), \
                patch.object(grid, 'evaluate_cluster_grid') as evaluate:
            report = grid.analyze_cluster_grid(ROOT / 'data')
        evaluate.assert_not_called()
        self.assertFalse(report['ok'])

    def test_cli_exports_preserves_data_and_previous_reports(self):
        protected = list((ROOT / 'data').glob('*.csv')) + [ROOT / 'reports' / name for name in (
            'cluster.json', 'cluster.md', 'cluster_initialization.json', 'cluster_initialization.md',
            'cluster_empty.json', 'cluster_empty.md', 'classification_grid.json', 'classification_comparison.json')]
        before = [path.read_bytes() for path in protected]
        with tempfile.TemporaryDirectory() as directory:
            output, markdown = Path(directory) / 'grid.json', Path(directory) / 'grid.md'
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/run_cluster_grid.py'),
                                     '--data-dir', str(ROOT / 'data'), '--output', str(output),
                                     '--markdown-output', str(markdown)], cwd=directory,
                                    capture_output=True, text=True, encoding='utf-8', timeout=45)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report, json.loads(output.read_text(encoding='utf-8')))
            self.assertEqual(markdown.read_text(encoding='utf-8'), grid.cluster_grid_markdown(report))
        self.assertEqual(before, [path.read_bytes() for path in protected])

    def test_cli_refuses_source_output_and_reports_invalid_data(self):
        command = [sys.executable, str(ROOT / 'scripts/run_cluster_grid.py')]
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([*command, '--data-dir', str(ROOT / 'data'),
                                     '--output', str(ROOT / 'data/texts.csv')], cwd=directory,
                                    capture_output=True, text=True, encoding='utf-8', timeout=15)
            self.assertEqual(result.returncode, 2)
            result = subprocess.run([*command, '--data-dir', str(Path(directory) / 'missing')],
                                    cwd=directory, capture_output=True, text=True, encoding='utf-8', timeout=15)
            self.assertEqual(result.returncode, 1)
            self.assertIsNone(json.loads(result.stdout)['analysis'])


if __name__ == '__main__':
    unittest.main()
