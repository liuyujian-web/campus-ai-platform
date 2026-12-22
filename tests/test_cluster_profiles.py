"""Frozen partition profiling, hand-calculated denominators and saved plots."""
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ml import cluster
from ml import cluster_grid
from ml import cluster_profiles as profiles
from ml.cluster_plot import plot_cluster_grid
from ml.cluster_snapshot import validate_cluster_snapshot


ROOT = Path(__file__).resolve().parents[1]
HAS_MATPLOTLIB = importlib.util.find_spec('matplotlib') is not None


def saved_grid():
    return json.loads(profiles.FROZEN_INPUT.read_text(encoding='utf-8'))


def toy_partition():
    R = np.array([[1., 0., 0.], [1., 1., 0.], [0., 0., 1.], [0., 0., 0.]])
    X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
    labels = np.array([0, 0, 1, 1])
    centers = np.array([X[labels == i].mean(axis=0) for i in (0, 1)])
    items = [{'item_id': 'i0001', 'category': 'A'}, {'item_id': 'i0002', 'category': 'A'},
             {'item_id': 'i0003', 'category': 'B'}]
    return R, X, labels, centers, ['u0001', 'u0002', 'u0003', 'u0004'], items


class SnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frozen = saved_grid()

    def test_complete_saved_grid_validates_without_training_or_mutation(self):
        before = deepcopy(self.frozen)
        with patch.object(cluster, 'kmeans', side_effect=AssertionError('No fit')), \
                patch.object(cluster_grid, 'evaluate_cluster_grid', side_effect=AssertionError('No grid')):
            analysis = validate_cluster_snapshot(self.frozen)
        self.assertEqual(analysis['selection']['representative_run_id'], 'r002')
        self.assertEqual(self.frozen, before)

    def test_incomplete_config_changed_selection_summary_and_history_fail(self):
        mutations = [
            lambda r: r.update(ok=False), lambda r: r.update(protocol='other'),
            lambda r: r['analysis']['configuration'].update(seeds=[0]),
            lambda r: r['analysis']['results'].pop(),
            lambda r: r['analysis']['groups'].pop(),
            lambda r: r['analysis']['results'][0].update(seed=99),
            lambda r: r['analysis']['user_ids'].reverse(),
            lambda r: r['analysis']['results'][0]['labels'].pop(),
            lambda r: r['analysis']['results'][0]['labels'].__setitem__(0, 99),
            lambda r: r['analysis']['results'][0]['centers'][0].__setitem__(0, float('nan')),
            lambda r: r['analysis']['results'][0].update(inertia=-1),
            lambda r: r['analysis']['results'][0].update(silhouette=float('inf')),
            lambda r: r['analysis']['results'][0]['diagnostics']['history'].pop(),
            lambda r: r['analysis']['results'][0]['diagnostics']['history'][0].update(iteration=True),
            lambda r: r['analysis']['results'][0]['diagnostics']['history'][0].update(inertia=float('nan')),
            lambda r: r['analysis']['results'][0]['diagnostics']['history'][1].update(inertia=1e9),
            lambda r: r['analysis']['results'][0]['diagnostics']['history'][-1].update(inertia=0),
            lambda r: r['analysis']['results'][0]['diagnostics'].update(cluster_sizes=[1, 319]),
            lambda r: r['analysis']['results'][0]['diagnostics'].update(stop_reason='iteration_limit'),
            lambda r: r['analysis']['results'][0].update(eligible=False),
            lambda r: r['analysis']['groups'][0]['silhouette'].update(mean=.9),
            lambda r: r['analysis']['groups'][0]['stability']['pairs'][0].update(adjusted_rand_index=0),
            lambda r: r['analysis']['selection'].update(selected_group_id='g002'),
            lambda r: r['analysis']['selection'].update(representative_run_id='r001'),
        ]
        for index, mutate in enumerate(mutations):
            report = deepcopy(self.frozen)
            mutate(report)
            with self.subTest(mutation=index), self.assertRaises(ValueError):
                validate_cluster_snapshot(report)


class ProfileArithmeticTests(unittest.TestCase):
    def test_hand_calculated_category_pair_shares_and_user_coverage(self):
        arguments = toy_partition()
        saved = [a.copy() if isinstance(a, np.ndarray) else deepcopy(a) for a in arguments]
        report = profiles.profile_partition(*arguments)
        left, right = report['clusters']
        self.assertEqual(report['distinct_pairs'], 4)
        self.assertEqual(left['users'], 2)
        self.assertEqual(left['distinct_pairs'], 3)
        self.assertEqual(left['items_per_user'], {'mean': 1.5, 'median': 1.5, 'min': 1, 'max': 2})
        a, b = left['categories']
        self.assertEqual(a, {'category': 'A', 'item_count': 2, 'distinct_pairs': 3,
                             'pair_share': 1., 'global_pair_share': .75, 'share_difference': .25,
                             'users_with_category': 2, 'user_coverage': 1.})
        self.assertEqual(b['pair_share'], 0.)
        self.assertEqual(b['share_difference'], -.25)
        self.assertEqual(right['categories'][1]['pair_share'], 1.)
        self.assertEqual(right['categories'][1]['user_coverage'], .5)
        self.assertEqual(right['zero_interaction_user_ids'], ['u0004'])
        for a, b in zip(arguments, saved):
            if isinstance(a, np.ndarray):
                np.testing.assert_array_equal(a, b)
            else:
                self.assertEqual(a, b)

    def test_item_centroid_weights_are_distinct_from_binary_coverage(self):
        report = profiles.profile_partition(*toy_partition())
        top = report['clusters'][0]['items_by_centroid_weight'][0]
        self.assertEqual(top['item_id'], 'i0001')
        self.assertAlmostEqual(top['centroid_weight'], (1 + 1/np.sqrt(2))/2, places=8)
        self.assertEqual(top['users'], 2)
        self.assertEqual(top['user_coverage'], 1.)
        self.assertEqual(top['global_user_coverage'], .5)
        self.assertNotEqual(top['centroid_weight'], top['user_coverage'])

    def test_zero_only_cluster_has_undefined_pair_shares_and_no_invented_interest(self):
        R = np.array([[1., 0.], [0., 1.], [0., 0.], [0., 0.]])
        X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
        labels = np.array([0, 0, 1, 1])
        centers = np.array([X[:2].mean(axis=0), X[2:].mean(axis=0)])
        items = [{'item_id': 'i0001', 'category': 'A'}, {'item_id': 'i0002', 'category': 'B'}]
        report = profiles.profile_partition(R, X, labels, centers, ['a', 'b', 'c', 'd'], items)
        zero = report['clusters'][1]
        self.assertEqual(zero['distinct_pairs'], 0)
        self.assertEqual(zero['zero_interaction_user_ids'], ['c', 'd'])
        for category in zero['categories']:
            self.assertIsNone(category['pair_share'])
            self.assertIsNone(category['share_difference'])
            self.assertEqual(category['user_coverage'], 0.)
        self.assertEqual([row['item_id'] for row in zero['items_by_centroid_weight']], ['i0001', 'i0002'])

    def test_invalid_alignment_assignments_and_nonmean_centers_are_rejected(self):
        for change in ('labels', 'centers', 'items', 'ids', 'features', 'binary'):
            args = list(toy_partition())
            if change == 'labels':
                args[2][0] = 1
            elif change == 'centers':
                args[3][0] += .01
            elif change == 'items':
                args[5].pop()
            elif change == 'ids':
                args[4][0] = args[4][1]
            elif change == 'features':
                args[1] *= 2
            else:
                args[0][0, 0] = 2
            with self.subTest(change=change), self.assertRaises(ValueError):
                profiles.profile_partition(*args)


class ProfileReportTests(unittest.TestCase):
    def test_report_reproduces_without_training_and_all_totals_reconcile(self):
        with patch.object(cluster, 'kmeans', side_effect=AssertionError('No fit')), \
                patch.object(cluster_grid, 'evaluate_cluster_grid', side_effect=AssertionError('No grid')):
            report = profiles.analyze_cluster_profiles(ROOT / 'data')
        self.assertTrue(report['ok'])
        self.assertEqual(report, json.loads((ROOT / 'reports/cluster_profiles.json').read_text(encoding='utf-8')))
        self.assertEqual(profiles.cluster_profiles_markdown(report),
                         (ROOT / 'reports/cluster_profiles.md').read_text(encoding='utf-8'))
        analysis = report['analysis']
        self.assertEqual(analysis['representative']['run_id'], 'r002')
        self.assertEqual([row['users'] for row in analysis['clusters']], [168, 152])
        self.assertEqual(sum(row['distinct_pairs'] for row in analysis['clusters']), analysis['distinct_pairs'])
        member_ids = [uid for row in analysis['clusters'] for uid in row['user_ids']]
        self.assertEqual(sorted(member_ids), [f'u{i + 1:04d}' for i in range(320)])
        for row in analysis['clusters']:
            self.assertEqual(sum(c['distinct_pairs'] for c in row['categories']), row['distinct_pairs'])
            self.assertAlmostEqual(sum(c['pair_share'] for c in row['categories']), 1.)
            self.assertEqual(sum(item['users'] for item in row['items_by_centroid_weight']), row['distinct_pairs'])
        zero_ids = [uid for row in analysis['clusters'] for uid in row['zero_interaction_user_ids']]
        self.assertEqual(zero_ids, ['u0320'])
        left = analysis['clusters'][0]
        self.assertEqual(left['silhouette']['below_negative_tolerance_users'], 3)
        self.assertEqual(left['silhouette']['near_zero_users'], 1)
        zero = next(row for row in left['lowest_silhouette_users'] if row['user_id'] == 'u0320')
        self.assertLess(abs(zero['silhouette']), profiles.DISPLAY_TOLERANCE)
        self.assertNotEqual(zero['silhouette'], 0.)  # raw score remains unchanged

    def test_stale_source_environment_features_code_or_metric_refuse_profile(self):
        frozen = saved_grid()
        mutations = [
            lambda a: a.update(source_content_sha256='changed'),
            lambda a: a.update(environment={}),
            lambda a: a.update(implementation_sha256={}),
            lambda a: a.update(feature_matrix_sha256='changed'),
            # A finite center passes structural validation but fails the data/mean check.
            lambda a: a['results'][1]['centers'][0].__setitem__(0, .5),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'grid.json'
            for index, mutate in enumerate(mutations):
                report = deepcopy(frozen)
                mutate(report['analysis'])
                path.write_text(json.dumps(report), encoding='utf-8')
                result = profiles.analyze_cluster_profiles(ROOT / 'data', frozen_path=path)
                with self.subTest(mutation=index):
                    self.assertFalse(result['ok'])
                    self.assertIsNone(result['analysis'])

    def test_invalid_data_or_missing_input_has_no_partial_profile(self):
        with patch.object(profiles, 'check_data', return_value={'ok': False, 'status': 'fail'}), \
                patch.object(profiles, 'load_all') as load:
            result = profiles.analyze_cluster_profiles(ROOT / 'data')
        load.assert_not_called()
        self.assertIsNone(result['analysis'])
        result = profiles.analyze_cluster_profiles(ROOT / 'data', frozen_path=ROOT / 'missing.json')
        self.assertFalse(result['ok'])
        self.assertIn('未完整完成', profiles.cluster_profiles_markdown(result))

    def test_cli_exports_and_preserves_sources_grid_and_historical_reports(self):
        protected = list((ROOT / 'data').glob('*.csv')) + [ROOT / 'reports' / name for name in (
            'cluster_grid.json', 'cluster_grid.md', 'cluster_empty.json', 'cluster_empty.md',
            'cluster_initialization.json', 'cluster_initialization.md', 'classification_grid.json',
            'classification_comparison.json', 'cluster.json', 'teacher_reference/cluster.json')]
        before = [path.read_bytes() for path in protected]
        with tempfile.TemporaryDirectory() as directory:
            output, markdown = Path(directory) / 'profile.json', Path(directory) / 'profile.md'
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/analyze_cluster_profiles.py'),
                                     '--data-dir', str(ROOT / 'data'), '--output', str(output),
                                     '--markdown-output', str(markdown)], cwd=directory,
                                    capture_output=True, text=True, encoding='utf-8', timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report, json.loads(output.read_text(encoding='utf-8')))
            self.assertEqual(markdown.read_text(encoding='utf-8'), profiles.cluster_profiles_markdown(report))
        self.assertEqual(before, [path.read_bytes() for path in protected])

    def test_both_cli_outputs_protect_frozen_input_and_its_hardlink(self):
        before = profiles.FROZEN_INPUT.read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            alias = Path(directory) / 'alias.json'
            os.link(profiles.FROZEN_INPUT, alias)
            command = [sys.executable, str(ROOT / 'scripts/analyze_cluster_profiles.py'), '--data-dir', str(ROOT / 'data')]
            for flag in ('--output', '--markdown-output'):
                for path in (profiles.FROZEN_INPUT, alias, ROOT / 'data/texts.csv'):
                    result = subprocess.run([*command, flag, str(path)], cwd=directory,
                                            capture_output=True, text=True, encoding='utf-8', timeout=15)
                    with self.subTest(flag=flag, path=path):
                        self.assertEqual(result.returncode, 2)
        self.assertEqual(before, profiles.FROZEN_INPUT.read_bytes())


class ClusterPlotTests(unittest.TestCase):
    def test_invalid_snapshot_fails_before_plotting_or_creating_output(self):
        report = saved_grid()
        report['analysis']['results'][59]['diagnostics']['history'].pop()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'curve.png'
            with self.assertRaises(ValueError):
                plot_cluster_grid(report, output)
            self.assertFalse(output.exists())

    @unittest.skipUnless(HAS_MATPLOTLIB, 'Optional Matplotlib is not installed.')
    def test_all_60_traces_and_points_are_plotted_without_loading_data_or_training(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.figure import Figure

        frozen, captured = saved_grid(), []
        save = Figure.savefig

        def capture(figure, *args, **kwargs):
            captured.append(figure)
            return save(figure, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory, \
                patch.object(cluster, 'kmeans', side_effect=AssertionError('No fit')), \
                patch.object(profiles, 'load_all', side_effect=AssertionError('No data load')), \
                patch.object(Figure, 'savefig', new=capture):
            before = plt.get_fignums()
            output = Path(directory) / 'grid.png'
            plot_cluster_grid(frozen, output)
            self.assertEqual(plt.get_fignums(), before)
            pixels = plt.imread(output)
            self.assertGreater(pixels.shape[0], 1000)
            self.assertGreater(float(pixels.std()), 0)
        axes = captured[0].axes
        self.assertEqual(len(axes), 12)
        for axis, group in zip(axes, frozen['analysis']['groups']):
            runs = [row for row in frozen['analysis']['results'] if row['group_id'] == group['group_id']]
            self.assertEqual(len(axis.lines), 5)
            for line, run in zip(axis.lines, runs):
                history = run['diagnostics']['history']
                np.testing.assert_array_equal(line.get_xdata(), [point['iteration'] for point in history])
                np.testing.assert_array_equal(line.get_ydata(), [point['inertia'] for point in history])

    @unittest.skipUnless(HAS_MATPLOTLIB, 'Optional Matplotlib is not installed.')
    def test_cli_exports_svg_and_rejects_input_alias_and_source_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'grid.json'
            source.write_bytes(profiles.FROZEN_INPUT.read_bytes())
            output = Path(directory) / 'grid.svg'
            command = [sys.executable, str(ROOT / 'scripts/plot_cluster_grid.py'), '--input', str(source),
                       '--data-dir', str(ROOT / 'data')]
            result = subprocess.run([*command, '--output', str(output)], cwd=directory,
                                    capture_output=True, text=True, encoding='utf-8', timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('<svg', output.read_text(encoding='utf-8'))
            for path in (source, ROOT / 'data/texts.csv'):
                alias = Path(directory) / ('source.png' if path == source else 'data.png')
                os.link(path, alias)
                before = path.read_bytes()
                result = subprocess.run([*command, '--output', str(alias)], cwd=directory,
                                        capture_output=True, text=True, encoding='utf-8', timeout=15)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(path.read_bytes(), before)

    def test_cli_rejects_source_directory_bad_suffix_and_failed_report(self):
        with tempfile.TemporaryDirectory() as directory:
            failed = Path(directory) / 'failed.json'
            failed.write_text('{"ok": false}', encoding='utf-8')
            command = [sys.executable, str(ROOT / 'scripts/plot_cluster_grid.py'), '--input', str(failed),
                       '--data-dir', str(ROOT / 'data')]
            for output in (ROOT / 'data/chart.png', Path(directory) / 'chart.csv', Path(directory) / 'failed.png'):
                result = subprocess.run([*command, '--output', str(output)], cwd=directory,
                                        capture_output=True, text=True, encoding='utf-8', timeout=15)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
