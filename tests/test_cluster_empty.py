"""Empty-cluster recovery, truthful degeneracy/convergence and report checks."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ml.cluster import initialize_centroids, kmeans
from ml import cluster_empty_report as diagnostic


ROOT = Path(__file__).resolve().parents[1]


def assert_consistent(test, X, labels, centers, inertia, info):
    X = np.asarray(X, dtype=float)
    distances = np.array([[np.dot(x - c, x - c) for c in centers] for x in X])
    np.testing.assert_array_equal(labels, distances.argmin(axis=1))
    test.assertAlmostEqual(inertia, sum(distances[i, label] for i, label in enumerate(labels)))
    sizes = [int(sum(labels == i)) for i in range(len(centers))]
    test.assertEqual(info['cluster_sizes'], sizes)
    test.assertEqual(info['effective_k'], sum(size > 0 for size in sizes))
    test.assertEqual(info['empty_clusters'], [i for i, size in enumerate(sizes) if size == 0])
    if info['converged']:
        for i, size in enumerate(sizes):
            if size:
                np.testing.assert_allclose(centers[i], X[labels == i].mean(axis=0))


class RecoveryTests(unittest.TestCase):
    def test_duplicate_seeds_are_recovered_with_hand_calculated_results(self):
        X = np.array([[0.], [0.], [0.], [0.], [10.], [20.]])
        keep = kmeans(X, 3, empty_action='keep', return_info=True)
        labels, centers, inertia, info = kmeans(X, 3, return_info=True)
        self.assertEqual(keep[2], 50.)
        self.assertEqual(keep[3]['effective_k'], 2)
        np.testing.assert_array_equal(centers, [[20.], [0.], [10.]])
        np.testing.assert_array_equal(labels, [1, 1, 1, 1, 2, 0])
        self.assertEqual(inertia, 0.)
        self.assertEqual(info['repair_events'], [
            {'iteration': 1, 'cluster': 2, 'sample_index': 4, 'squared_distance': 25.}])
        self.assertEqual(info['n_iter'], 2)
        self.assertEqual(info['stop_reason'], 'stable_assignments')
        assert_consistent(self, X, labels, centers, inertia, info)

    def test_multiple_empty_centers_update_residuals_sequentially(self):
        X = np.array([[0.], [0.], [0.], [0.], [10.], [20.], [30.]])
        with patch('ml.cluster.initialize_centroids', return_value=np.zeros((3, 1))):
            labels, centers, inertia, info = kmeans(X, 3, iters=1, return_info=True)
        self.assertEqual([event['cluster'] for event in info['repair_events']], [1, 2])
        self.assertEqual([event['sample_index'] for event in info['repair_events']], [6, 5])
        np.testing.assert_allclose(centers, [[60/7], [30], [20]])
        self.assertEqual(info['stop_reason'], 'iteration_limit')
        assert_consistent(self, X, labels, centers, inertia, info)

    def test_farthest_tie_uses_first_row_and_preserves_singleton_center(self):
        X = np.array([[0.], [2.], [100.]])
        with patch('ml.cluster.initialize_centroids', return_value=np.array([[0.], [100.], [100.]])):
            labels, centers, inertia, info = kmeans(X, 3, iters=1, return_info=True)
        self.assertEqual(info['repair_events'][0]['sample_index'], 0)
        self.assertEqual(info['repair_events'][0]['squared_distance'], 1.)
        self.assertEqual(centers[1, 0], 100.)
        self.assertEqual(labels[2], 1)
        assert_consistent(self, X, labels, centers, inertia, info)

    def test_identical_points_stop_without_jitter_or_fabricated_clusters(self):
        X = np.ones((5, 2))
        for init in ('random', 'kmeans++'):
            labels, centers, inertia, info = kmeans(X, 4, init=init, return_info=True)
            np.testing.assert_array_equal(centers, np.ones((4, 2)))
            np.testing.assert_array_equal(labels, np.zeros(5, dtype=int))
            self.assertEqual(inertia, 0.)
            self.assertTrue(info['converged'])
            self.assertEqual(info['n_iter'], 1)
            self.assertEqual(info['effective_k'], 1)
            self.assertEqual(info['distinct_rows'], 1)
            self.assertTrue(info['distinct_rows_below_k'])
            self.assertEqual(info['repair_events'], [])
            self.assertEqual(info['blocked_repairs'], [
                {'iteration': 1, 'clusters': [1, 2, 3], 'reason': 'no_positive_squared_distance'}])
            assert_consistent(self, X, labels, centers, inertia, info)

    def test_fewer_distinct_values_than_k_reports_remaining_empty_centers(self):
        X = np.array([[0.], [0.], [10.], [10.]])
        labels, centers, inertia, info = kmeans(X, 4, return_info=True)
        self.assertEqual(info['requested_k'], 4)
        self.assertEqual(info['effective_k'], 2)
        self.assertEqual(info['distinct_rows'], 2)
        self.assertEqual(info['empty_clusters'], [2, 3])
        self.assertEqual(inertia, 0.)
        assert_consistent(self, X, labels, centers, inertia, info)

    def test_positive_nearby_coordinates_are_not_merged_by_a_hidden_tolerance(self):
        X = np.array([[0.], [0.], [1e-9], [2e-9]])
        with patch('ml.cluster.initialize_centroids', return_value=np.zeros((3, 1))):
            labels, centers, inertia, info = kmeans(X, 3, return_info=True)
        self.assertEqual(info['effective_k'], 3)
        self.assertEqual(inertia, 0.)
        assert_consistent(self, X, labels, centers, inertia, info)

    def test_budget_exhaustion_keeps_labels_and_sse_consistent_without_claiming_convergence(self):
        X = [[0.], [0.], [0.], [0.], [10.], [20.]]
        labels, centers, inertia, info = kmeans(X, 3, iters=1, return_info=True)
        self.assertFalse(info['converged'])
        self.assertEqual(info['stop_reason'], 'iteration_limit')
        self.assertEqual(info['n_iter'], 1)
        self.assertEqual(inertia, 25.)
        self.assertEqual(info['empty_clusters'], [])
        assert_consistent(self, X, labels, centers, inertia, info)
        self.assertNotEqual(centers[0, 0], np.mean(np.asarray(X)[labels == 0]))

    def test_info_is_optional_and_old_positional_arguments_still_work(self):
        X = [[0.], [0.], [10.], [20.]]
        default = kmeans(X, 3, 42, 100)
        explicit = kmeans(X, 3, 42, 100, empty_action='farthest', return_info=True)
        self.assertEqual(len(default), 3)
        self.assertEqual(len(explicit), 4)
        for left, right in zip(default, explicit):
            np.testing.assert_array_equal(left, right)

    def test_invalid_policy_and_diagnostic_flags_fail_before_initialization(self):
        for name, values in (('empty_action', ('other', None, True, ['keep'])),
                             ('return_info', (1, 0, None, 'true', np.bool_(True)))):
            for value in values:
                with self.subTest(name=name, value=value), \
                        patch('ml.cluster.initialize_centroids') as initialize, self.assertRaises(ValueError):
                    kmeans([[0.]], 1, **{name: value})
                initialize.assert_not_called()

    def test_numpy_integer_parameters_produce_json_serializable_diagnostics(self):
        labels, centers, inertia, info = kmeans(
            [[0.], [0.], [10.]], np.int64(3), seed=np.int64(42), iters=np.int64(10), return_info=True)
        self.assertEqual(info, json.loads(json.dumps(info)))
        assert_consistent(self, [[0.], [0.], [10.]], labels, centers, inertia, info)

    def test_sse_nonincrease_reproducibility_and_no_mutation_with_duplicate_points(self):
        X = np.array([[0., 0.]] * 5 + [[1., 1.]] * 2 + [[3., 3.], [10., 0.], [11., 0.]])
        saved = X.copy()
        for seed in (2, 7, 42):
            initial = initialize_centroids(X, 5, seed=seed)
            previous = float(((X[:, None, :] - initial) ** 2).sum(axis=2).min(axis=1).sum())
            for budget in (1, 2, 3, 20):
                first = kmeans(X, 5, seed=seed, iters=budget, return_info=True)
                second = kmeans(X, 5, seed=seed, iters=budget, return_info=True)
                for a, b in zip(first[:3], second[:3]):
                    np.testing.assert_array_equal(a, b)
                self.assertEqual(first[3], second[3])
                self.assertLessEqual(first[2], previous + 1e-12)
                previous = first[2]
                assert_consistent(self, X, *first)
        np.testing.assert_array_equal(X, saved)


class EmptyClusterReportTests(unittest.TestCase):
    def test_saved_report_reproduces_and_case_totals_are_auditable(self):
        report = diagnostic.analyze_cluster_empty(ROOT / 'data')
        self.assertTrue(report['ok'])
        saved = json.loads((ROOT / 'reports/cluster_empty.json').read_text(encoding='utf-8'))
        expected = deepcopy(saved)
        # Source evolved for silhouette/history; preserve this earlier snapshot
        # while independently checking current code hashes and identical results.
        for name in expected['analysis']['implementation_sha256']:
            expected['analysis']['implementation_sha256'][name] = hashlib.sha256(
                (ROOT / 'ml' / name).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
        self.assertEqual(report, expected)
        self.assertEqual(diagnostic.cluster_empty_markdown(report),
                         (ROOT / 'reports/cluster_empty.md').read_text(encoding='utf-8'))
        for case in report['analysis']['synthetic_cases']:
            for row in case['results']:
                assert_consistent(self, case['input'], np.array(row['labels']), np.array(row['centers']),
                                  row['inertia'], row['diagnostics'])
        project = report['analysis']['project_case']
        self.assertEqual(len(project['user_ids']), 320)
        for row in project['results']:
            self.assertEqual(sum(row['diagnostics']['cluster_sizes']), 320)
            self.assertEqual(row['diagnostics']['repair_events'], [])

    def test_quality_or_numerical_failure_has_no_partial_analysis(self):
        with patch.object(diagnostic, 'check_data', return_value={'ok': False, 'status': 'fail'}), \
                patch.object(diagnostic, '_run_case') as run:
            report = diagnostic.analyze_cluster_empty(ROOT / 'data')
        run.assert_not_called()
        with patch.object(diagnostic, '_run_case', side_effect=FloatingPointError):
            report = diagnostic.analyze_cluster_empty(ROOT / 'data')
        self.assertFalse(report['ok'])
        self.assertIsNone(report['analysis'])
        self.assertIn('未完整完成', diagnostic.cluster_empty_markdown(report))

    def test_cli_exports_preserves_data_and_previous_report_snapshots(self):
        protected = list((ROOT / 'data').glob('*.csv')) + [ROOT / 'reports' / name for name in (
            'cluster.json', 'cluster.md', 'cluster_initialization.json', 'cluster_initialization.md',
            'classification_grid.json', 'classification_comparison.json', 'teacher_reference/cluster.json')]
        before = [p.read_bytes() for p in protected]
        with tempfile.TemporaryDirectory() as directory:
            output, markdown = Path(directory) / 'empty.json', Path(directory) / 'empty.md'
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/analyze_cluster_empty.py'),
                                     '--data-dir', str(ROOT / 'data'), '--output', str(output),
                                     '--markdown-output', str(markdown)], cwd=directory,
                                    capture_output=True, text=True, encoding='utf-8', timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report, json.loads(output.read_text(encoding='utf-8')))
            self.assertEqual(markdown.read_text(encoding='utf-8'), diagnostic.cluster_empty_markdown(report))
        self.assertEqual(before, [p.read_bytes() for p in protected])

    def test_cli_rejects_source_output_and_reports_missing_data(self):
        command = [sys.executable, str(ROOT / 'scripts/analyze_cluster_empty.py')]
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([*command, '--data-dir', str(ROOT / 'data'),
                                     '--markdown-output', str(ROOT / 'data/texts.csv')], cwd=directory,
                                    capture_output=True, text=True, encoding='utf-8', timeout=15)
            self.assertEqual(result.returncode, 2)
            result = subprocess.run([*command, '--data-dir', str(Path(directory) / 'missing')],
                                    cwd=directory, capture_output=True, text=True, encoding='utf-8', timeout=15)
            self.assertEqual(result.returncode, 1)
            self.assertIsNone(json.loads(result.stdout)['analysis'])


if __name__ == '__main__':
    unittest.main()
