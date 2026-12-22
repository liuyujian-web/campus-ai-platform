"""Frozen-input integrity, phase isolation, hand-calculated errors and exports."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ml import classification_comparison as comparison
from ml import classification_grid as grid
from ml.data import load_all
from ml.text_features import CharVectorizer, LABELS
from ml.text_split import split_text_groups


ROOT = Path(__file__).resolve().parents[1]


class StubModel:
    def __init__(self, **params):
        pass

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.arange(len(X), dtype=np.int64) % 4


def model_patch(model=StubModel):
    return patch.dict(comparison.SV.MODELS, {name: model for name in comparison.FAMILIES})


def fixture():
    parts = {name: [{'text_id': f'{name}{i}', 'text': prefix + str(i), 'label': label,
                     'label_source': 'groupA'} for i, label in enumerate(LABELS)]
             for name, prefix in (('train', '学习训'), ('validation', '学习验'), ('test', '学习测'))}
    with model_patch():
        evaluated = grid.evaluate_validation_grid(parts['train'], parts['validation'])
    selected = {name: next(row for row in evaluated['results'] if row['candidate_id'] == candidate)
                for name, candidate in evaluated['selection']['selected_by_model'].items()}
    return parts, selected


class MetricsTests(unittest.TestCase):
    def test_hand_calculated_matrix_per_class_and_macro(self):
        scores = comparison.classification_metrics([0, 0, 1, 2], [0, 1, 1, 1])
        self.assertEqual(scores['confusion_matrix'], [[1, 1, 0, 0], [0, 1, 0, 0],
                                                       [0, 1, 0, 0], [0, 0, 0, 0]])
        self.assertEqual(scores['accuracy'], .5)
        self.assertEqual(scores['per_class']['abuse'],
                         {'precision': 1., 'recall': .5, 'f1': 2/3, 'support': 2, 'predicted': 1})
        self.assertEqual(scores['per_class']['ad']['precision'], 1/3)
        self.assertEqual(scores['per_class']['ad']['f1'], .5)
        self.assertEqual(scores['per_class']['normal']['f1'], 0.)
        self.assertEqual(scores['per_class']['privacy']['f1'], 0.)
        self.assertEqual(scores['macro_f1'], (2/3 + .5) / 4)

    def test_invalid_labels_shapes_and_empty_arrays_fail(self):
        for truth, predicted in (([], []), ([0], [0, 1]), ([[0]], [[0]]),
                                 ([0.], [0]), ([0], [0.]), ([4], [0]), ([0], [-1]),
                                 ([0], [np.nan]), ([True], [0])):
            with self.subTest(truth=truth, predicted=predicted), self.assertRaises(ValueError):
                comparison.classification_metrics(truth, predicted)


class FrozenComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load_all(ROOT / 'data')['texts']
        cls.parts = split_text_groups(cls.rows)
        cls.frozen = json.loads(comparison.FROZEN_INPUT.read_text(encoding='utf-8'))

    def test_actual_frozen_input_locks_the_four_previous_selections(self):
        selected = comparison.validate_frozen_grid(self.frozen, self.rows, self.parts)
        self.assertEqual({name: row['candidate_id'] for name, row in selected.items()},
                         {'logreg': 'c001', 'knn': 'c008', 'nb': 'c010', 'tree': 'c012'})

    def test_changed_input_metadata_configuration_and_selection_rejected(self):
        def mutate(report, key, value):
            report['analysis'][key] = value

        changes = [
            lambda r: r.update(ok=False), lambda r: r.update(protocol='other'),
            lambda r: mutate(r, 'source_content_sha256', 'changed'),
            lambda r: mutate(r, 'candidate_grid_sha256', 'changed'),
            lambda r: mutate(r, 'optimizer', 'old'),
            lambda r: mutate(r, 'environment', {}),
            lambda r: mutate(r, 'implementation_sha256', {}),
            lambda r: mutate(r, 'split', {}),
            lambda r: mutate(r, 'candidate_count', 77),
            lambda r: r['analysis']['results'].pop(),
            lambda r: r['analysis']['results'][0]['params'].update(lr=123),
            lambda r: r['analysis']['results'][0]['validation'].update(macro_f1=float('nan')),
            lambda r: r['analysis']['selection']['selected_by_model'].update(logreg='c002'),
            lambda r: r['analysis']['selection'].update(test_evaluated=True),
        ]
        for index, change in enumerate(changes):
            frozen = deepcopy(self.frozen)
            change(frozen)
            with self.subTest(change=index), self.assertRaises(ValueError):
                comparison.validate_frozen_grid(frozen, self.rows, self.parts)
        rows = deepcopy(self.rows)
        rows[0]['label_source'] = 'changed'
        with self.assertRaises(ValueError):
            comparison.validate_frozen_grid(self.frozen, rows, self.parts)

    def test_four_validation_checks_precede_every_test_transform_and_prediction(self):
        parts, selected = fixture()
        events, fitted_texts = [], []
        original_transform, original_fit = CharVectorizer.transform, CharVectorizer.fit

        def transform(vectorizer, documents):
            documents = list(documents)
            partition = next(name for name, rows in parts.items()
                             if documents == [row['text'] for row in rows])
            events.append(('transform', partition))
            return original_transform(vectorizer, documents)

        def fit(vectorizer, documents):
            fitted_texts.append(list(documents))
            return original_fit(vectorizer, documents)

        class Observed(StubModel):
            def fit(self, X, y):
                events.append(('fit', len(X)))
                return self

            def predict(self, X):
                events.append(('predict', len(X)))
                return super().predict(X)

        with model_patch(Observed), patch.object(CharVectorizer, 'transform', new=transform), \
                patch.object(CharVectorizer, 'fit', new=fit), \
                patch.object(grid, 'evaluate_validation_grid', side_effect=AssertionError('No grid rerun')):
            result = comparison.evaluate_comparison(parts, selected)
        self.assertEqual(events, [('transform', 'train'), ('transform', 'validation'),
                                  ('fit', 4), ('predict', 4)] * 4
                         + [('transform', 'test'), ('predict', 4)] * 4)
        self.assertEqual(fitted_texts, [[row['text'] for row in parts['train']]] * 4)
        self.assertEqual(list(result['models']), list(comparison.FAMILIES))

    def test_reproduction_failure_prevents_test_access(self):
        parts, selected = fixture()
        test_texts = [row['text'] for row in parts['test']]
        transform = CharVectorizer.transform

        def guard(vectorizer, documents):
            self.assertNotEqual(list(documents), test_texts)
            return transform(vectorizer, documents)

        for changed in ('scores', 'features'):
            chosen = deepcopy(selected)
            if changed == 'scores':
                chosen['tree']['validation']['accuracy'] = .5
            else:
                chosen['tree']['feature_diagnostics']['vocabulary_sha256'] = 'changed'
            with self.subTest(changed=changed), model_patch(), \
                    patch.object(CharVectorizer, 'transform', new=guard), self.assertRaises(ValueError):
                comparison.evaluate_comparison(parts, chosen)

    def test_test_label_changes_only_change_error_analysis_not_selections_or_predictions(self):
        parts, selected = fixture()
        changed, saved = deepcopy(parts), deepcopy(selected)
        changed['test'][1]['label'] = 'abuse'
        changed['test'][1]['text'] = changed['test'][0]['text']
        changed['test'][2]['label_source'] = 'injected_marker'
        changed['test'][2]['label'] = 'ad'
        with model_patch():
            before = comparison.evaluate_comparison(parts, selected)
            after = comparison.evaluate_comparison(changed, selected)
        self.assertEqual(selected, saved)
        self.assertEqual(after['test_text_only_stored_label_error_floor'], 0)
        for name in comparison.FAMILIES:
            self.assertEqual([r['predicted_label'] for r in before['models'][name]['predictions']],
                             [r['predicted_label'] for r in after['models'][name]['predictions']])
            self.assertEqual(after['models'][name]['error_analysis']['errors'], 2)
            self.assertEqual(after['models'][name]['error_analysis']['by_label_source']['injected_marker'],
                             {'rows': 1, 'errors': 1})

    def test_conflicting_text_lower_bound_and_pairwise_counts(self):
        parts, selected = fixture()
        parts['test'][1]['text'] = parts['test'][0]['text']

        class Constant(StubModel):
            def predict(self, X):
                # Validation must still reproduce the stub grid.
                self.calls = getattr(self, 'calls', 0) + 1
                return super().predict(X) if self.calls == 1 else np.zeros(len(X), dtype=int)

        with model_patch(Constant):
            report = comparison.evaluate_comparison(parts, selected)
        self.assertEqual(report['test_text_only_stored_label_error_floor'], 1)
        for row in report['models'].values():
            self.assertEqual(row['error_analysis']['conflicting_text_rows'], 2)
            self.assertEqual(row['error_analysis']['errors_in_conflicting_text_rows'], 1)
            self.assertEqual(row['error_analysis']['error_text_ids'], ['test1', 'test2', 'test3'])
        self.assertEqual(len(report['pairwise']), 6)
        for row in report['pairwise']:
            self.assertEqual(row['disagreements'], 0)
            self.assertEqual(row['both_wrong'], 3)

    def test_invalid_test_prediction_fails_without_partial_report(self):
        parts, selected = fixture()

        class Invalid(StubModel):
            def predict(self, X):
                self.calls = getattr(self, 'calls', 0) + 1
                return super().predict(X) if self.calls == 1 else np.full(len(X), 99, dtype=int)

        with model_patch(Invalid), patch.object(comparison, 'validate_frozen_grid', return_value=selected), \
                patch.object(comparison, 'split_text_groups', return_value=parts):
            report = comparison.analyze_classification_comparison(ROOT / 'data')
        self.assertFalse(report['ok'])
        self.assertIsNone(report['analysis'])

    def test_quality_and_frozen_failures_stop_before_evaluation(self):
        with patch.object(comparison, 'evaluate_comparison') as evaluate, \
                patch.object(comparison, 'check_data', return_value={'ok': False, 'status': 'fail'}):
            self.assertFalse(comparison.analyze_classification_comparison(ROOT / 'data')['ok'])
        evaluate.assert_not_called()
        with patch.object(comparison, 'evaluate_comparison') as evaluate:
            report = comparison.analyze_classification_comparison(ROOT / 'data', frozen_path=ROOT / 'missing.json')
        self.assertFalse(report['ok'])
        evaluate.assert_not_called()


class ComparisonReportTests(unittest.TestCase):
    def test_actual_report_reproduction_and_consistent_audit_totals(self):
        report = comparison.analyze_classification_comparison(ROOT / 'data')
        saved = json.loads((ROOT / 'reports/classification_comparison.json').read_text(encoding='utf-8'))
        self.assertTrue(report['ok'])
        self.assertEqual(report['status'], 'warn')
        self.assertEqual(report, saved)
        self.assertEqual(comparison.classification_comparison_markdown(report),
                         (ROOT / 'reports/classification_comparison.md').read_text(encoding='utf-8'))
        for row in report['analysis']['models'].values():
            predictions = row['predictions']
            truth = [LABELS.index(p['stored_label']) for p in predictions]
            predicted = [LABELS.index(p['predicted_label']) for p in predictions]
            self.assertEqual(row['test'], comparison.classification_metrics(truth, predicted))
            self.assertEqual(sum(map(sum, row['test']['confusion_matrix'])), 137)
            self.assertEqual(sum(v['errors'] for v in row['error_analysis']['by_label_source'].values()),
                             row['error_analysis']['errors'])

    def test_cli_exports_and_preserves_sources_and_historical_reports(self):
        protected = list((ROOT / 'data').glob('*.csv')) + [
            ROOT / f'reports/{name}.json' for name in
            ('classification_grid', 'supervised', 'supervised_grouped', 'logreg_training', 'logreg_optimizer')]
        before = [path.read_bytes() for path in protected]
        with tempfile.TemporaryDirectory() as directory:
            output, markdown = Path(directory) / 'comparison.json', Path(directory) / 'comparison.md'
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/compare_classifiers.py'),
                                     '--data-dir', str(ROOT / 'data'), '--output', str(output),
                                     '--markdown-output', str(markdown)], cwd=directory,
                                    capture_output=True, text=True, encoding='utf-8', timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report, json.loads(output.read_text(encoding='utf-8')))
            self.assertEqual(markdown.read_text(encoding='utf-8'), comparison.classification_comparison_markdown(report))
        self.assertEqual(before, [path.read_bytes() for path in protected])

    def test_cli_protects_frozen_input_and_hardlink_for_both_output_types(self):
        before = comparison.FROZEN_INPUT.read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            alias = Path(directory) / 'alias.json'
            os.link(comparison.FROZEN_INPUT, alias)
            for flag in ('--output', '--markdown-output'):
                for path in (comparison.FROZEN_INPUT, alias):
                    with self.subTest(flag=flag, path=path):
                        result = subprocess.run([sys.executable, str(ROOT / 'scripts/compare_classifiers.py'),
                                                 '--data-dir', str(ROOT / 'data'), flag, str(path)],
                                                cwd=directory, capture_output=True, text=True,
                                                encoding='utf-8', timeout=15)
                        self.assertEqual(result.returncode, 2)
        self.assertEqual(before, comparison.FROZEN_INPUT.read_bytes())


if __name__ == '__main__':
    unittest.main()
