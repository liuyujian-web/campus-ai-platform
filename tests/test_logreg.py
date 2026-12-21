"""Independent numeric checks for mean-loss softmax regression."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ml.supervised import LogisticRegression, _softmax_loss_gradient
from ml.logreg_report import analyze_logreg_optimizer
from ml.text_features import CharVectorizer


ROOT = Path(__file__).resolve().parents[1]


def objective(X, y, w, b, l2):
    # Independent reference: logaddexp.reduce instead of the production exp/sum kernel.
    scores = X @ w + b
    return float(np.mean(np.logaddexp.reduce(scores, axis=1) - scores[np.arange(len(y)), y])
                 + l2 * np.sum(w * w) / 2)


class LogisticRegressionTests(unittest.TestCase):
    def test_hand_calculated_first_step_averages_weights_and_bias(self):
        X, y = np.array([[2.], [0.], [0.]]), np.array([0, 1, 1])
        model = LogisticRegression(lr=0.3, epochs=1, l2=0.7).fit(X, y)
        np.testing.assert_allclose(model.w_, [[0.1, -0.1]], atol=1e-15)
        np.testing.assert_allclose(model.b_, [-0.05, 0.05], atol=1e-15)

    def test_all_parameter_gradients_match_central_differences_with_regularization(self):
        rng = np.random.default_rng(23)
        X, y = rng.normal(size=(7, 3)), np.array([0, 1, 2, 0, 2, 1, 2])
        w, b = rng.normal(size=(3, 3)), rng.normal(size=3)
        for l2 in (0, 0.37):
            loss, dw, db = _softmax_loss_gradient(X, y, w, b, l2)
            self.assertAlmostEqual(loss, objective(X, y, w, b, l2), places=12)
            for param, gradient in ((w, dw), (b, db)):
                numeric = np.zeros_like(param)
                for index in np.ndindex(param.shape):
                    original = param[index]
                    param[index] = original + 1e-6
                    plus = objective(X, y, w, b, l2)
                    param[index] = original - 1e-6
                    minus = objective(X, y, w, b, l2)
                    param[index] = original
                    numeric[index] = (plus - minus) / 2e-6
                np.testing.assert_allclose(gradient, numeric, rtol=1e-6, atol=1e-9)

    def test_l2_changes_only_weight_gradient_without_sample_scaling(self):
        X, y = np.array([[1., 2.], [3., 4.], [0., 1.]]), np.array([0, 1, 0])
        w, b = np.array([[0.2, -0.3], [0.5, 0.8]]), np.array([0.1, -0.4])
        a, aw, ab = _softmax_loss_gradient(X, y, w, b, 0)
        c, cw, cb = _softmax_loss_gradient(X, y, w, b, 0.4)
        self.assertAlmostEqual(c - a, 0.2 * np.sum(w ** 2))
        np.testing.assert_allclose(cw - aw, 0.4 * w)
        np.testing.assert_array_equal(cb, ab)

    def test_repeating_training_rows_preserves_entire_training_result(self):
        X = np.array([[1., -1.], [0., 2.], [-2., 0.], [1., 3.]])
        y = np.array([0, 1, 2, 1])
        for l2 in (0, 0.2):
            first = LogisticRegression(lr=0.1, epochs=45, l2=l2).fit(X, y)
            repeat = LogisticRegression(lr=0.1, epochs=45, l2=l2).fit(np.tile(X, (5, 1)), np.tile(y, 5))
            np.testing.assert_allclose(first.w_, repeat.w_, atol=1e-14)
            np.testing.assert_allclose(first.b_, repeat.b_, atol=1e-14)

    def test_moderate_step_decreases_objective_and_learns_separable_examples(self):
        X = np.array([[2., 0.], [1., 0.], [0., 2.], [0., 1.], [-2., -2.], [-1., -1.]])
        y = np.array([0, 0, 1, 1, 2, 2])
        losses = []
        for epochs in (1, 2, 5, 20, 100):
            model = LogisticRegression(lr=0.1, epochs=epochs, l2=0.01).fit(X, y)
            losses.append(objective(X, y, model.w_, model.b_, 0.01))
        self.assertTrue(all(a > b for a, b in zip(losses, losses[1:])))
        np.testing.assert_array_equal(model.predict(X), y)

    def test_stable_loss_on_large_logits_without_clipping(self):
        X = np.array([[1.], [-1.]])
        w, b = np.array([[1000., -1000.]]), np.zeros(2)
        with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
            loss, dw, db = _softmax_loss_gradient(X, np.array([1, 0]), w, b, 0)
        self.assertEqual(loss, 2000)
        np.testing.assert_allclose(dw, [[1, -1]])
        np.testing.assert_allclose(db, [0, 0])

    def test_probability_rows_are_finite_normalized_and_map_integer_classes(self):
        X, y = [[-1.], [0.], [1.]], np.array([-7, 3, 42])
        model = LogisticRegression(epochs=10).fit(X, y)
        probabilities = model.predict_proba(X)
        np.testing.assert_array_equal(model.classes_, [-7, 3, 42])
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue((probabilities >= 0).all())
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        np.testing.assert_array_equal(model.predict(X), model.classes_[probabilities.argmax(axis=1)])

    def test_one_class_and_empty_prediction_shapes(self):
        model = LogisticRegression(epochs=2).fit([[1., 2.]], np.array([8]))
        np.testing.assert_array_equal(model.predict_proba([[3., 4.]]), [[1.]])
        np.testing.assert_array_equal(model.predict([[3., 4.]]), [8])
        self.assertEqual(model.predict_proba(np.empty((0, 2))).shape, (0, 1))
        self.assertEqual(model.predict(np.empty((0, 2))).shape, (0,))

    def test_refit_resets_parameters_and_does_not_mutate_inputs(self):
        X, y = np.array([[1.], [2.], [3.]]), np.array([0, 1, 0])
        before = X.copy(), y.copy()
        model = LogisticRegression(epochs=4).fit(X, y)
        w, b = model.w_.copy(), model.b_.copy()
        model.fit(X, y)
        np.testing.assert_array_equal(model.w_, w)
        np.testing.assert_array_equal(model.b_, b)
        np.testing.assert_array_equal(X, before[0])
        np.testing.assert_array_equal(y, before[1])

    def test_invalid_hyperparameters_are_rejected(self):
        for name, values in (('lr', (0, -1, True, '0.1', np.nan, np.inf)),
                             ('l2', (-1, True, '0', np.nan, np.inf)),
                             ('epochs', (0, -1, True, 2.5, '2'))):
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    LogisticRegression(**{name: value})

    def test_invalid_training_shapes_types_and_values_are_rejected(self):
        pairs = [([], []), ([1., 2.], [0, 1]), ([[], []], [0, 1]),
                 ([[1.]], []), ([[1.]], [[0]]), ([[1.]], [0.0]),
                 ([[1.]], [True]), ([[1.]], ['0']), ([[np.nan]], [0]),
                 ([[np.inf]], [0]), ([[1j]], [0]), ([['1']], [0])]
        for X, y in pairs:
            with self.subTest(X=X, y=y), self.assertRaises(ValueError):
                LogisticRegression().fit(X, y)

    def test_prediction_requires_fit_matching_features_and_finite_values(self):
        for method in ('predict', 'predict_proba'):
            with self.assertRaises(ValueError):
                getattr(LogisticRegression(), method)([[1.]])
            model = LogisticRegression(epochs=1).fit([[1.], [2.]], [0, 1])
            for X in ([[1., 2.]], [[np.nan]], [[np.inf]], ['text']):
                with self.subTest(method=method, X=X), self.assertRaises(ValueError):
                    getattr(model, method)(X)

    def test_overflowing_training_fails_without_replacing_previous_fit(self):
        model = LogisticRegression(lr=0.5, epochs=2).fit([[1.], [2.]], [0, 1])
        w, b = model.w_.copy(), model.b_.copy()
        with self.assertRaises(FloatingPointError):
            model.fit([[1e308], [-1e308]], [0, 1])
        np.testing.assert_array_equal(model.w_, w)
        np.testing.assert_array_equal(model.b_, b)


class LogisticReportTests(unittest.TestCase):
    def test_saved_training_only_report_reproduces(self):
        report = analyze_logreg_optimizer(ROOT / 'data')
        self.assertTrue(report['ok'])
        self.assertEqual(report, json.loads((ROOT / 'reports/logreg_optimizer.json').read_text(encoding='utf-8')))
        self.assertEqual(report['analysis']['training_rows'], 538)
        self.assertEqual(report['analysis']['vocabulary_size'], 416)
        self.assertTrue(all(report['analysis']['checks'].values()))

    def test_diagnostic_never_transforms_holdout_or_predicts(self):
        from ml.data import load_all
        from ml.text_split import split_text_groups

        partitions = split_text_groups(load_all(ROOT / 'data')['texts'])
        expected = [row['text'] for row in partitions['train']]
        transformed = []
        real_transform = CharVectorizer.transform

        def transform(vectorizer, documents):
            documents = list(documents)
            transformed.append(documents)
            return real_transform(vectorizer, documents)

        with patch.object(CharVectorizer, 'transform', new=transform), \
                patch.object(LogisticRegression, 'predict', side_effect=AssertionError('No scoring')), \
                patch.object(LogisticRegression, 'predict_proba', side_effect=AssertionError('No scoring')):
            report = analyze_logreg_optimizer(ROOT / 'data')
        self.assertTrue(report['ok'])
        self.assertEqual(transformed, [expected, []])

    def test_cli_reproduces_and_rejects_invalid_sources_and_source_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'report.json'
            command = [sys.executable, str(ROOT / 'scripts/analyze_logreg.py')]
            result = subprocess.run([*command, '--data-dir', str(ROOT / 'data'), '--output', str(output)],
                                    cwd=directory, capture_output=True, text=True, encoding='utf-8', timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), json.loads(output.read_text(encoding='utf-8')))
            result = subprocess.run([*command, '--data-dir', str(Path(directory) / 'missing')],
                                    cwd=directory, capture_output=True, text=True, encoding='utf-8', timeout=15)
            self.assertEqual(result.returncode, 1)
            self.assertIsNone(json.loads(result.stdout)['analysis'])
            result = subprocess.run([*command, '--data-dir', str(ROOT / 'data'),
                                     '--output', str(ROOT / 'data/texts.csv')],
                                    cwd=directory, capture_output=True, text=True, encoding='utf-8', timeout=15)
            self.assertEqual(result.returncode, 2)


if __name__ == '__main__':
    unittest.main()
