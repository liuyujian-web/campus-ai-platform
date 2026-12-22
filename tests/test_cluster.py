"""Hand-calculated seeding and Lloyd-update invariants, plus read-only exports."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from ml.cluster import initialize_centroids, kmeans
from ml import cluster_initialization as diagnostic
from ml.data import build_matrix, load_all


ROOT = Path(__file__).resolve().parents[1]


class InitializationTests(unittest.TestCase):
    def test_random_matches_original_seeded_row_sampling(self):
        X = np.arange(24).reshape(8, 3)
        expected = X[np.random.default_rng(42).choice(8, 4, replace=False)]
        actual = initialize_centroids(X, 4)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.dtype, np.float64)
        actual[0, 0] = -100
        np.testing.assert_array_equal(X, np.arange(24).reshape(8, 3))

    def test_kmeans_plus_plus_uses_squared_nearest_distances(self):
        rng = Mock()
        rng.integers.return_value = 0
        rng.choice.side_effect = [2, 1]
        with patch('ml.cluster.np.random.default_rng', return_value=rng):
            centers = initialize_centroids([[0.], [1.], [3.]], 3, init='kmeans++')
        rng.integers.assert_called_once_with(3)
        first, second = rng.choice.call_args_list
        np.testing.assert_allclose(first.kwargs['p'], [0, .1, .9])
        np.testing.assert_allclose(second.kwargs['p'], [0, 1, 0])
        np.testing.assert_array_equal(centers, [[0.], [3.], [1.]])

    def test_kmeans_plus_plus_probability_normalization_does_not_overflow(self):
        rng = Mock()
        rng.integers.return_value = 0
        rng.choice.return_value = 2
        with patch('ml.cluster.np.random.default_rng', return_value=rng):
            initialize_centroids([[0.], [1e154], [1.2e154]], 2, init='kmeans++')
        np.testing.assert_allclose(rng.choice.call_args.kwargs['p'], [0, 1/2.44, 1.44/2.44])

    def test_identical_data_uses_deterministic_fallback_without_random_retries(self):
        rng = Mock()
        rng.integers.return_value = 2
        with patch('ml.cluster.np.random.default_rng', return_value=rng):
            centers = initialize_centroids(np.ones((4, 2)), 4, init='kmeans++')
        rng.choice.assert_not_called()
        np.testing.assert_array_equal(centers, np.ones((4, 2)))

    def test_duplicates_and_more_centers_than_distinct_values_remain_finite(self):
        X = [[0.], [0.], [10.], [10.]]
        for init in ('random', 'kmeans++'):
            centers = initialize_centroids(X, 4, seed=7, init=init)
            self.assertEqual(centers.shape, (4, 1))
            self.assertEqual(set(centers.ravel()), {0., 10.})
            labels, centers, inertia = kmeans(X, 4, seed=7, init=init)
            self.assertEqual(len(set(labels)), 2)  # two distinct values cannot give four first-tie clusters
            self.assertEqual(inertia, 0.)
            self.assertTrue(np.isfinite(centers).all())

    def test_seed_reproduces_without_touching_global_rng_or_input(self):
        X = np.random.default_rng(8).normal(size=(20, 3))
        saved = X.copy()
        for init in ('random', 'kmeans++'):
            np.random.seed(34)
            expected = np.random.random(4)
            np.random.seed(34)
            first = initialize_centroids(X, 6, seed=8, init=init)
            np.testing.assert_array_equal(np.random.random(4), expected)
            np.testing.assert_array_equal(first, initialize_centroids(X, 6, seed=8, init=init))
            self.assertEqual(len(set(map(tuple, first))), 6)
            np.testing.assert_array_equal(X, saved)

    def test_invalid_matrix_shape_type_and_values_are_rejected(self):
        for X in ([], [1, 2], [[], []], np.zeros((2, 1, 1)), [[1], [2, 3]],
                  [['1']], [[True]], [[1j]], [[np.nan]], [[np.inf]]):
            for function in (initialize_centroids, kmeans):
                with self.subTest(X=X, function=function.__name__), self.assertRaises(ValueError):
                    function(X, 1)

    def test_invalid_parameters_fail_clearly(self):
        for function in (initialize_centroids, kmeans):
            for key, values in (('k', (0, -1, 3, True, 1., '1')),
                                ('seed', (-1, True, 1., None, '42')),
                                ('init', ('other', None, 1, ['random']))):
                for value in values:
                    parameters = {'k': 1, key: value}
                    with self.subTest(function=function.__name__, key=key, value=value), \
                            self.assertRaises(ValueError):
                        function([[0.], [1.]], **parameters)
        for iters in (0, -1, True, 1., None, '2'):
            with self.subTest(iters=iters), self.assertRaises(ValueError):
                kmeans([[0.], [1.]], 1, iters=iters)

    def test_unrepresentable_distances_fail_instead_of_returning_nan_or_inf(self):
        with self.assertRaises(FloatingPointError):
            initialize_centroids([[1e308], [-1e308]], 2, init='kmeans++')
        with self.assertRaises(FloatingPointError):
            kmeans([[1e308], [-1e308]], 1)


class LloydUpdateTests(unittest.TestCase):
    def test_single_cluster_updates_to_mean_before_stopping(self):
        for init in ('random', 'kmeans++'):
            for iters in (1, 100):
                labels, centers, inertia = kmeans([[0.], [2.], [10.]], 1, iters=iters, init=init)
                np.testing.assert_array_equal(labels, [0, 0, 0])
                np.testing.assert_array_equal(centers, [[4.]])
                self.assertEqual(inertia, 56.)

    def test_iteration_limit_returns_nearest_labels_and_matching_sse(self):
        with patch('ml.cluster.initialize_centroids', return_value=np.array([[0.], [2.]])):
            labels, centers, inertia = kmeans([[0.], [2.], [3.], [10.]], 2, iters=1)
        np.testing.assert_array_equal(centers, [[0.], [5.]])
        np.testing.assert_array_equal(labels, [0, 0, 1, 1])
        self.assertEqual(inertia, 33.)

    def test_hand_calculated_two_clusters_have_mean_centers(self):
        X = np.array([[0., 0.], [2., 0.], [10., 0.], [12., 0.]])
        with patch('ml.cluster.initialize_centroids', return_value=np.array([[0., 0.], [12., 0.]])):
            labels, centers, inertia = kmeans(X, 2)
        np.testing.assert_array_equal(labels, [0, 0, 1, 1])
        np.testing.assert_array_equal(centers, [[1., 0.], [11., 0.]])
        self.assertEqual(inertia, 4.)

    def test_ties_use_first_center_and_a_single_sample_is_supported(self):
        labels, centers, inertia = kmeans([[3., 5.]], 1, init='kmeans++')
        np.testing.assert_array_equal(labels, [0])
        np.testing.assert_array_equal(centers, [[3., 5.]])
        self.assertEqual(inertia, 0.)
        labels, centers, inertia = kmeans(np.zeros((3, 2)), 3)
        np.testing.assert_array_equal(labels, [0, 0, 0])
        self.assertEqual(inertia, 0.)

    def test_reproducible_sse_nonincrease_and_input_preservation(self):
        X = np.random.default_rng(78).normal(size=(35, 4))
        saved = X.copy()
        for init in ('random', 'kmeans++'):
            initial = initialize_centroids(X, 5, seed=9, init=init)
            previous = float(((X[:, None, :] - initial) ** 2).sum(axis=2).min(axis=1).sum())
            for iters in (1, 2, 3, 10):
                first = kmeans(X, 5, 9, iters, init=init)
                second = kmeans(X, 5, 9, iters, init=init)
                for a, b in zip(first, second):
                    np.testing.assert_array_equal(a, b)
                labels, centers, inertia = first
                distances = ((X[:, None, :] - centers) ** 2).sum(axis=2)
                np.testing.assert_array_equal(labels, distances.argmin(axis=1))
                self.assertAlmostEqual(inertia, distances.min(axis=1).sum())
                self.assertLessEqual(inertia, previous + 1e-12)
                previous = inertia
        np.testing.assert_array_equal(X, saved)


class InitializationReportTests(unittest.TestCase):
    def test_saved_report_reproduces_and_assignments_match_independent_distance_check(self):
        report = diagnostic.analyze_cluster_initialization(ROOT / 'data')
        saved = json.loads((ROOT / 'reports/cluster_initialization.json').read_text(encoding='utf-8'))
        self.assertTrue(report['ok'])
        # This report is a snapshot from the preceding commit. Preserve its
        # bytes and compare numerical content, not old source fingerprints.
        for key in ('features', 'configuration', 'results', 'source_content_sha256', 'feature_matrix_sha256'):
            self.assertEqual(report['analysis'][key], saved['analysis'][key])
        for name, digest in report['analysis']['implementation_sha256'].items():
            self.assertEqual(digest, hashlib.sha256(
                (ROOT / 'ml' / name).read_text(encoding='utf-8').encode('utf-8')).hexdigest())
        self.assertIn('keep', diagnostic.cluster_initialization_markdown(report))
        data = load_all(ROOT / 'data')
        R = build_matrix(data['inter'], len(data['users']), len(data['items']))
        X = (R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)).astype(np.float64)
        self.assertEqual(report['analysis']['features']['shape'], [320, 60])
        self.assertEqual(report['analysis']['features']['zero_rows'], 1)
        for row in report['analysis']['results']:
            labels = np.array([a['cluster'] for a in row['assignments']])
            centers = np.array(row['centers'])
            # Loop reference uses dot products rather than the production broadcast kernel.
            distances = np.array([[np.dot(x-c, x-c) for c in centers] for x in X])
            np.testing.assert_array_equal(labels, distances.argmin(axis=1))
            self.assertAlmostEqual(row['inertia'], sum(distances[i, label] for i, label in enumerate(labels)))
            self.assertEqual(sum(row['cluster_sizes']), 320)
            self.assertLessEqual(row['inertia'], row['initial_inertia'] + 1e-12)

    def test_quality_or_numerical_failure_suppresses_all_results(self):
        with patch.object(diagnostic, 'check_data', return_value={'ok': False, 'status': 'fail'}), \
                patch.object(diagnostic, 'load_all') as load:
            report = diagnostic.analyze_cluster_initialization(ROOT / 'data')
        load.assert_not_called()
        self.assertIsNone(report['analysis'])
        with patch.object(diagnostic, 'kmeans', side_effect=FloatingPointError):
            report = diagnostic.analyze_cluster_initialization(ROOT / 'data')
        self.assertFalse(report['ok'])
        self.assertIsNone(report['analysis'])
        self.assertIn('未完整完成', diagnostic.cluster_initialization_markdown(report))

    def test_cli_exports_without_changing_data_or_historical_reports(self):
        protected = list((ROOT / 'data').glob('*.csv')) + [
            ROOT / 'reports/cluster.json', ROOT / 'reports/cluster.md',
            ROOT / 'reports/teacher_reference/cluster.json', ROOT / 'reports/classification_grid.json',
            ROOT / 'reports/classification_comparison.json']
        before = [p.read_bytes() for p in protected]
        with tempfile.TemporaryDirectory() as directory:
            output, markdown = Path(directory) / 'initialization.json', Path(directory) / 'initialization.md'
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/analyze_cluster_initialization.py'),
                                     '--data-dir', str(ROOT / 'data'), '--output', str(output),
                                     '--markdown-output', str(markdown)], cwd=directory,
                                    capture_output=True, text=True, encoding='utf-8', timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report, json.loads(output.read_text(encoding='utf-8')))
            self.assertEqual(markdown.read_text(encoding='utf-8'), diagnostic.cluster_initialization_markdown(report))
        self.assertEqual(before, [p.read_bytes() for p in protected])

    def test_cli_rejects_source_outputs_and_reports_invalid_data(self):
        command = [sys.executable, str(ROOT / 'scripts/analyze_cluster_initialization.py')]
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([*command, '--data-dir', str(ROOT / 'data'),
                                     '--output', str(ROOT / 'data/texts.csv')], cwd=directory,
                                    capture_output=True, text=True, encoding='utf-8', timeout=15)
            self.assertEqual(result.returncode, 2)
            markdown = Path(directory) / 'failure.md'
            result = subprocess.run([*command, '--data-dir', str(Path(directory) / 'missing'),
                                     '--markdown-output', str(markdown)], cwd=directory,
                                    capture_output=True, text=True, encoding='utf-8', timeout=15)
            self.assertEqual(result.returncode, 1)
            self.assertIsNone(json.loads(result.stdout)['analysis'])
            self.assertIn('未完整完成', markdown.read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
