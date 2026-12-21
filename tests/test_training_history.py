"""Checkpoint semantics, unchanged optimization, training-only export and plots."""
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

from ml.logreg_report import analyze_logreg_training
from ml.supervised import LogisticRegression
from ml.text_features import CharVectorizer
from ml.training_plot import history_from_report, plot_training_report


ROOT = Path(__file__).resolve().parents[1]
HAS_MATPLOTLIB = importlib.util.find_spec('matplotlib') is not None


def objective(X, y, w, b, l2):
    scores = X @ w + b
    return float(np.mean(np.logaddexp.reduce(scores, axis=1) - scores[np.arange(len(y)), y])
                 + l2 * np.sum(w * w) / 2)


def small_report():
    return {'ok': True, 'analysis': {
        'scope': 'training rows only', 'completed_updates': 1, 'config': {'lr': 0.2, 'l2': 0.01},
        'history': [{'epoch': 0, 'objective': 0.7, 'weight_gradient_l2': 0.3, 'bias_gradient_l2': 0.1},
                    {'epoch': 1, 'objective': 0.6, 'weight_gradient_l2': 0.2, 'bias_gradient_l2': 0.0}]}}


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[2., 0.], [0., 1.], [-1., 0.]])
        self.y = np.array([0, 1, 1])

    def test_initial_and_post_update_checkpoints_match_independent_objective(self):
        model = LogisticRegression(lr=0.2, epochs=8, l2=0.03, record_history=True).fit(self.X, self.y)
        self.assertEqual([row['epoch'] for row in model.history_], list(range(9)))
        self.assertEqual(model.n_iter_, 8)
        self.assertAlmostEqual(model.history_[0]['objective'], np.log(2))
        for epoch in (1, 3, 8):
            prefix = LogisticRegression(lr=0.2, epochs=epoch, l2=0.03).fit(self.X, self.y)
            self.assertAlmostEqual(model.history_[epoch]['objective'],
                                   objective(self.X, self.y, prefix.w_, prefix.b_, 0.03), places=14)

    def test_final_gradient_norms_match_numerical_differences(self):
        model = LogisticRegression(lr=0.2, epochs=4, l2=0.1, record_history=True).fit(self.X, self.y)
        last = model.history_[-1]
        for parameter, field in ((model.w_, 'weight_gradient_l2'), (model.b_, 'bias_gradient_l2')):
            gradient = np.zeros_like(parameter)
            for index in np.ndindex(parameter.shape):
                saved = parameter[index]
                parameter[index] = saved + 1e-6
                plus = objective(self.X, self.y, model.w_, model.b_, 0.1)
                parameter[index] = saved - 1e-6
                minus = objective(self.X, self.y, model.w_, model.b_, 0.1)
                parameter[index] = saved
                gradient[index] = (plus - minus) / 2e-6
            self.assertAlmostEqual(last[field], np.linalg.norm(gradient), places=8)

    def test_recording_leaves_parameters_and_predictions_exactly_unchanged(self):
        plain = LogisticRegression(epochs=15).fit(self.X, self.y)
        traced = LogisticRegression(epochs=15, record_history=True).fit(self.X, self.y)
        np.testing.assert_array_equal(plain.w_, traced.w_)
        np.testing.assert_array_equal(plain.b_, traced.b_)
        np.testing.assert_array_equal(plain.predict_proba(self.X), traced.predict_proba(self.X))
        self.assertEqual(plain.history_, [])

    def test_history_access_is_a_copy_and_requires_fit(self):
        with self.assertRaises(ValueError):
            _ = LogisticRegression().history_
        model = LogisticRegression(epochs=2, record_history=True).fit(self.X, self.y)
        copied = model.history_
        copied[0]['objective'] = -100
        copied.pop()
        self.assertEqual(len(model.history_), 3)
        self.assertGreater(model.history_[0]['objective'], 0)

    def test_refits_replace_history_and_failed_refit_preserves_previous_state(self):
        model = LogisticRegression(epochs=3, record_history=True).fit(self.X, self.y)
        saved, w = model.history_, model.w_.copy()
        with self.assertRaises(FloatingPointError):
            model.fit([[1e308], [-1e308]], [0, 1])
        self.assertEqual(model.history_, saved)
        np.testing.assert_array_equal(model.w_, w)
        model.epochs = 1
        model.fit(self.X, self.y)
        self.assertEqual(len(model.history_), 2)
        model.record_history = False
        model.fit(self.X, self.y)
        self.assertEqual(model.history_, [])

    def test_record_history_rejects_non_booleans_in_init_and_fit(self):
        for value in (None, 'yes', 1, 0, [], np.bool_(True)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                LogisticRegression(record_history=value)
        model = LogisticRegression()
        model.record_history = 'yes'
        with self.assertRaises(ValueError):
            model.fit(self.X, self.y)

    def test_increasing_loss_is_logged_without_early_stopping_or_filtering(self):
        model = LogisticRegression(lr=100, epochs=5, l2=0, record_history=True).fit(
            [[1.], [2.], [3.]], [0, 1, 0])
        values = [row['objective'] for row in model.history_]
        self.assertTrue(any(right > left for left, right in zip(values, values[1:])))
        self.assertEqual(model.n_iter_, 5)
        self.assertEqual(len(values), 6)

    def test_one_class_history_preserves_zero_loss_and_gradients(self):
        model = LogisticRegression(epochs=3, record_history=True).fit(self.X, [7, 7, 7])
        self.assertEqual(len(model.history_), 4)
        for row in model.history_:
            self.assertEqual([row[field] for field in ('objective', 'weight_gradient_l2', 'bias_gradient_l2')],
                             [0, 0, 0])


class TrainingReportTests(unittest.TestCase):
    def test_saved_trace_reproduces_and_matches_previous_optimizer_diagnostic(self):
        report = analyze_logreg_training(ROOT / 'data')
        self.assertEqual(report, json.loads((ROOT / 'reports/logreg_training.json').read_text(encoding='utf-8')))
        previous = json.loads((ROOT / 'reports/logreg_optimizer.json').read_text(encoding='utf-8'))
        analysis = report['analysis']
        self.assertEqual({key: value for key, value in analysis.items()
                          if key not in ('history', 'completed_updates')}, previous['analysis'])
        self.assertEqual(len(analysis['history']), 401)
        self.assertEqual(analysis['history'][-1]['objective'], analysis['final_objective'])
        self.assertEqual(analysis['history'][-1]['weight_gradient_l2'], analysis['final_weight_gradient_l2'])
        self.assertEqual(analysis['history'][-1]['bias_gradient_l2'], analysis['final_bias_gradient_l2'])

    def test_report_never_transforms_holdout_or_generates_predictions(self):
        from ml.data import load_all
        from ml.text_split import split_text_groups
        expected = [row['text'] for row in split_text_groups(load_all(ROOT / 'data')['texts'])['train']]
        observed, transform = [], CharVectorizer.transform

        def capture(vectorizer, documents):
            values = list(documents)
            observed.append(values)
            return transform(vectorizer, values)

        with patch.object(CharVectorizer, 'transform', new=capture), \
                patch.object(LogisticRegression, 'predict', side_effect=AssertionError('No predictions')), \
                patch.object(LogisticRegression, 'predict_proba', side_effect=AssertionError('No predictions')):
            report = analyze_logreg_training(ROOT / 'data')
        self.assertTrue(report['ok'])
        self.assertEqual(observed, [expected, []])

    def test_recording_cli_exports_reproducible_json_and_protects_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, str(ROOT / 'scripts/record_logreg_training.py')]
            output = Path(directory) / 'trace.json'
            result = subprocess.run([*command, '--data-dir', str(ROOT / 'data'), '--output', str(output)],
                                    cwd=directory, capture_output=True, text=True, encoding='utf-8', timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), json.loads(output.read_text(encoding='utf-8')))
            result = subprocess.run([*command, '--data-dir', str(Path(directory) / 'absent')],
                                    cwd=directory, capture_output=True, text=True, encoding='utf-8', timeout=15)
            self.assertEqual(result.returncode, 1)
            self.assertIsNone(json.loads(result.stdout)['analysis'])
            result = subprocess.run([*command, '--data-dir', str(ROOT / 'data'),
                                     '--output', str(ROOT / 'data/texts.csv')],
                                    cwd=directory, capture_output=True, text=True, encoding='utf-8', timeout=15)
            self.assertEqual(result.returncode, 2)


class PlotTests(unittest.TestCase):
    def test_rejects_failed_incomplete_nonfinite_negative_and_misnumbered_history(self):
        reports = [None, {}, {'ok': False}, small_report()]
        reports[-1]['analysis']['completed_updates'] = 2
        for field, value in (('epoch', 2), ('epoch', True), ('objective', float('nan')),
                             ('weight_gradient_l2', float('inf')), ('bias_gradient_l2', -1),
                             ('objective', True)):
            report = small_report()
            report['analysis']['history'][1][field] = value
            reports.append(report)
        for report in reports:
            with self.subTest(report=report), self.assertRaises(ValueError):
                history_from_report(report)

    @unittest.skipUnless(HAS_MATPLOTLIB, 'Optional Matplotlib is not installed.')
    def test_plot_uses_all_logged_points_and_closes_figure_without_training(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.figure import Figure

        report = small_report()
        captured = []
        save = Figure.savefig

        def capture(figure, *args, **kwargs):
            captured.append(figure)
            return save(figure, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory, \
                patch.object(Figure, 'savefig', new=capture), \
                patch.object(LogisticRegression, 'fit', side_effect=AssertionError('No training')):
            output = Path(directory) / 'curve.png'
            before = plt.get_fignums()
            plot_training_report(report, output)
            pixels = plt.imread(output)
            self.assertGreater(pixels.shape[0], 100)
            self.assertGreater(float(pixels.std()), 0)
            self.assertEqual(plt.get_fignums(), before)
        axes = captured[0].axes
        self.assertEqual(len(axes), 2)
        np.testing.assert_array_equal(axes[0].lines[0].get_xdata(), [0, 1])
        np.testing.assert_allclose(axes[0].lines[0].get_ydata(), [0.7, 0.6])
        np.testing.assert_allclose(axes[1].lines[0].get_ydata(), [0.3, 0.2])
        np.testing.assert_allclose(axes[1].lines[1].get_ydata(), [0.1, 0])

    @unittest.skipUnless(HAS_MATPLOTLIB, 'Optional Matplotlib is not installed.')
    def test_plot_cli_exports_svg_and_protects_input_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'trace.json'
            source.write_text(json.dumps(small_report()), encoding='utf-8')
            output = Path(directory) / 'curve.svg'
            command = [sys.executable, str(ROOT / 'scripts/plot_logreg_training.py'), '--input', str(source)]
            result = subprocess.run([*command, '--output', str(output)], cwd=directory,
                                    capture_output=True, text=True, encoding='utf-8', timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('<svg', output.read_text(encoding='utf-8'))
            alias = Path(directory) / 'alias.png'
            os.link(source, alias)
            original = source.read_bytes()
            result = subprocess.run([*command, '--output', str(alias)], cwd=directory,
                                    capture_output=True, text=True, encoding='utf-8', timeout=15)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(source.read_bytes(), original)

    def test_plot_cli_rejects_data_directory_and_invalid_suffix_before_drawing(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, str(ROOT / 'scripts/plot_logreg_training.py'),
                       '--data-dir', directory]
            for output in (Path(directory) / 'source.png', Path(directory).parent / 'invalid.csv'):
                result = subprocess.run([*command, '--output', str(output)], cwd=directory,
                                        capture_output=True, text=True, encoding='utf-8', timeout=15)
                self.assertEqual(result.returncode, 2)


if __name__ == '__main__':
    unittest.main()
