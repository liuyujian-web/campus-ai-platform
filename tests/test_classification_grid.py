"""Fixed-grid coverage, validation-only selection, failures and report exports."""
from collections import Counter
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

from ml import classification_grid as grid
from ml.data import load_all
from ml.text_features import CharVectorizer, LABELS
from ml.text_split import split_text_groups


ROOT = Path(__file__).resolve().parents[1]


def partitions():
    return {part: [{'text_id': f'{part}{i}', 'text': prefix + str(i), 'label': label}
                   for i, label in enumerate(LABELS)]
            for part, prefix in (('train', '学习训'), ('validation', '学习验'), ('test', '学习测'))}


class StubModel:
    def __init__(self, **params):
        self.params = params

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.arange(len(X), dtype=np.int64) % 4


def model_patch(model=StubModel):
    return patch.dict(grid.SV.MODELS, {name: model for name in ('logreg', 'knn', 'nb', 'tree')})


class CandidateGridTests(unittest.TestCase):
    def test_declared_grid_is_unique_complete_and_ordered(self):
        candidates = grid.classification_candidates()
        self.assertEqual(len(candidates), 78)
        self.assertEqual([row['candidate_id'] for row in candidates], [f'c{i:03d}' for i in range(1, 79)])
        signatures = [json.dumps({key: row[key] for key in ('features', 'model', 'params')}, sort_keys=True)
                      for row in candidates]
        self.assertEqual(len(set(signatures)), 78)
        self.assertEqual(Counter(row['model'] for row in candidates),
                         {'logreg': 36, 'knn': 18, 'nb': 6, 'tree': 18})
        self.assertEqual(candidates[0]['params'], {'lr': 0.2, 'l2': 0.001, 'epochs': 400})
        self.assertEqual(candidates[-1]['params'], {'max_depth': 10})
        self.assertEqual(candidates[0]['features'], {'ngram_range': [1, 1], 'weighting': 'count', 'min_df': 1})
        self.assertEqual(candidates[-1]['features'], {'ngram_range': [1, 2], 'weighting': 'tfidf', 'min_df': 1})

    def test_candidate_configuration_objects_are_independent(self):
        first = grid.classification_candidates()
        saved = deepcopy(first)
        first[0]['params']['lr'] = 99
        first[0]['features']['ngram_range'][0] = 9
        self.assertEqual(grid.classification_candidates(), saved)
        self.assertEqual(first[1], saved[1])

    def test_fits_six_training_vocabularies_and_78_models_with_only_validation_predictions(self):
        parts, fit_documents, transform_documents, events = partitions(), [], [], []
        fit, transform = CharVectorizer.fit, CharVectorizer.transform

        def capture_fit(vectorizer, documents):
            values = list(documents)
            fit_documents.append(values)
            return fit(vectorizer, values)

        def capture_transform(vectorizer, documents):
            values = list(documents)
            transform_documents.append(values)
            return transform(vectorizer, values)

        class ObservedModel(StubModel):
            def fit(self, X, y):
                self.width = X.shape[1]
                events.append(('fit', len(X)))
                return self

            def predict(self, X):
                self_test.assertEqual(X.shape[1], self.width)
                events.append(('predict', len(X)))
                return super().predict(X)

        self_test = self
        with model_patch(ObservedModel), patch.object(CharVectorizer, 'fit', new=capture_fit), \
                patch.object(CharVectorizer, 'transform', new=capture_transform):
            result = grid.evaluate_validation_grid(parts['train'], parts['validation'])
        train_texts = [row['text'] for row in parts['train']]
        validation_texts = [row['text'] for row in parts['validation']]
        self.assertEqual(fit_documents, [train_texts] * 6)
        self.assertEqual(transform_documents, [train_texts, validation_texts] * 6)
        self.assertEqual(events, [('fit', 4), ('predict', 4)] * 78)
        self.assertEqual(result['candidate_count'], 78)
        self.assertFalse(result['selection']['test_evaluated'])
        self.assertFalse(result['selection']['refit'])
        self.assertEqual(result['selection']['selected_candidate_id'], 'c001')
        self.assertEqual(result['selection']['selected_by_model'],
                         {'logreg': 'c001', 'knn': 'c007', 'nb': 'c010', 'tree': 'c011'})

    def test_full_precision_f1_then_accuracy_then_declared_order(self):
        parts = partitions()
        scores = [{'accuracy': 0.7, 'macro_f1': 0.800001}] * 78
        scores[1] = {'accuracy': 0.5, 'macro_f1': 0.800002}
        scores[2] = {'accuracy': 0.6, 'macro_f1': 0.800002}
        scores[3] = {'accuracy': 0.6, 'macro_f1': 0.800002}
        with model_patch(), patch.object(grid, 'metrics', side_effect=scores):
            result = grid.evaluate_validation_grid(parts['train'], parts['validation'])
        self.assertEqual(result['selection']['selected_candidate_id'], 'c003')

    def test_fixed_class_metrics_have_hand_calculated_values(self):
        parts = partitions()

        class Constant(StubModel):
            def predict(self, X):
                return np.zeros(len(X), dtype=int)

        with model_patch(Constant):
            result = grid.evaluate_validation_grid(parts['train'], parts['validation'])
        self.assertEqual(result['results'][0]['validation'], {'accuracy': 0.25, 'macro_f1': 0.1})

    def test_missing_labels_and_exact_text_overlap_fail_before_fitting(self):
        for mutation in ('train_missing', 'validation_missing', 'overlap'):
            parts = partitions()
            if mutation == 'overlap':
                parts['validation'][0]['text'] = parts['train'][0]['text']
            else:
                part = 'train' if mutation == 'train_missing' else 'validation'
                parts[part][0]['label'] = 'normal'
            with self.subTest(mutation=mutation), model_patch(), \
                    patch.object(StubModel, 'fit') as fit, self.assertRaises(ValueError):
                grid.evaluate_validation_grid(parts['train'], parts['validation'])
            fit.assert_not_called()

    def test_numerical_candidate_failure_invalidates_entire_experiment(self):
        parts = partitions()
        with patch.object(grid, 'check_data', return_value={'ok': True, 'status': 'pass'}), \
                patch.object(grid, 'split_text_groups', return_value=parts), model_patch(), \
                patch.object(StubModel, 'fit', side_effect=FloatingPointError('private diagnostic text')):
            report = grid.analyze_classification_grid(ROOT / 'data')
        self.assertFalse(report['ok'])
        self.assertEqual(report['status'], 'fail')
        self.assertEqual(report['failed_candidate_id'], 'c001')
        self.assertIsNone(report['analysis'])
        self.assertNotIn('private diagnostic text', json.dumps(report))
        self.assertIn('实验未完整完成', grid.classification_grid_markdown(report))

    def test_invalid_prediction_shapes_classes_and_scores_are_rejected(self):
        parts = partitions()
        for predictions in (np.array([0]), np.array([0, 1, 2, 4]),
                            np.array([0., 1., 2., 3.]), np.array([0, 1, 2, -1]),
                            np.array([0, 1, 2, np.nan])):
            with self.subTest(predictions=predictions), model_patch(), \
                    patch.object(StubModel, 'predict', return_value=predictions), \
                    self.assertRaises(grid.CandidateFailure):
                grid.evaluate_validation_grid(parts['train'], parts['validation'])
        with model_patch(), patch.object(grid, 'metrics', return_value={'accuracy': np.nan, 'macro_f1': 0}), \
                self.assertRaises(grid.CandidateFailure):
            grid.evaluate_validation_grid(parts['train'], parts['validation'])

    def test_fixed_holdout_changes_do_not_change_grid_results_or_selection(self):
        parts = partitions()
        changed = deepcopy(parts)
        for i, row in enumerate(changed['test']):
            row['text'] = '新测试' * 5 + str(i)
            row['label'] = LABELS[(i + 1) % 4]
        reports = []
        for assignment in (parts, changed):
            with model_patch(), patch.object(grid, 'split_text_groups', return_value=assignment):
                reports.append(grid.analyze_classification_grid(ROOT / 'data'))
        self.assertTrue(all(report['ok'] for report in reports))
        before, after = [report['analysis'] for report in reports]
        self.assertEqual(before['results'], after['results'])
        self.assertEqual(before['selection'], after['selection'])

    def test_quality_failure_stops_before_grid(self):
        quality = {'ok': False, 'status': 'fail'}
        with patch.object(grid, 'check_data', return_value=quality), \
                patch.object(grid, 'evaluate_validation_grid') as evaluate:
            report = grid.analyze_classification_grid(ROOT / 'data')
        evaluate.assert_not_called()
        self.assertFalse(report['ok'])
        self.assertIsNone(report['analysis'])


class GridReportTests(unittest.TestCase):
    def test_markdown_is_identical_after_sorted_json_roundtrip(self):
        report = json.loads((ROOT / 'reports/classification_grid.json').read_text(encoding='utf-8'))
        reordered = deepcopy(report)
        reordered['analysis']['selection']['selected_by_model'] = dict(
            reversed(list(report['analysis']['selection']['selected_by_model'].items())))
        for row in reordered['analysis']['results']:
            row['params'] = dict(reversed(list(row['params'].items())))
            row['features'] = dict(reversed(list(row['features'].items())))
        self.assertEqual(grid.classification_grid_markdown(report), grid.classification_grid_markdown(reordered))

    def test_actual_report_reproduces_with_no_test_transform_and_training_only_vocabulary(self):
        parts = split_text_groups(load_all(ROOT / 'data')['texts'])
        allowed = ([row['text'] for row in parts['train']], [row['text'] for row in parts['validation']])
        transform, calls = CharVectorizer.transform, []

        def capture(vectorizer, documents):
            values = list(documents)
            self.assertIn(values, allowed)
            calls.append(values)
            return transform(vectorizer, values)

        with patch.object(CharVectorizer, 'transform', new=capture):
            report = grid.analyze_classification_grid(ROOT / 'data')
        self.assertEqual(calls, list(allowed) * 6)
        saved = json.loads((ROOT / 'reports/classification_grid.json').read_text(encoding='utf-8'))
        self.assertEqual(report, saved)
        self.assertTrue(report['ok'])
        self.assertEqual(report['status'], 'warn')  # stored-label conflicts persist
        self.assertEqual(grid.classification_grid_markdown(report),
                         (ROOT / 'reports/classification_grid.md').read_text(encoding='utf-8'))
        self.assertEqual(set(report['analysis']['split']['shared_exact_texts'].values()), {0})
        for row in report['analysis']['results']:
            self.assertEqual(row['feature_diagnostics']['validation_shape'][0], 225)
            self.assertNotIn('test', row)
            self.assertTrue(all(0 <= value <= 1 for value in row['validation'].values()))

    def test_cli_exports_json_and_markdown_without_changing_existing_reports(self):
        old_paths = [ROOT / 'reports/supervised.json', ROOT / 'reports/supervised_grouped.json',
                     ROOT / 'reports/logreg_optimizer.json', ROOT / 'reports/logreg_training.json']
        before = [path.read_bytes() for path in old_paths]
        with tempfile.TemporaryDirectory() as directory:
            output, markdown = Path(directory) / 'grid.json', Path(directory) / 'grid.md'
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/run_classification_grid.py'),
                                     '--data-dir', str(ROOT / 'data'), '--output', str(output),
                                     '--markdown-output', str(markdown)], cwd=directory,
                                    capture_output=True, text=True, encoding='utf-8', timeout=90)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report, json.loads(output.read_text(encoding='utf-8')))
            self.assertEqual(markdown.read_text(encoding='utf-8'), grid.classification_grid_markdown(report))
            self.assertEqual(report['analysis']['candidate_count'], 78)
        self.assertEqual(before, [path.read_bytes() for path in old_paths])

    def test_cli_failure_has_no_selected_model_and_writes_failure_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            markdown = Path(directory) / 'failure.md'
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/run_classification_grid.py'),
                                     '--data-dir', str(Path(directory) / 'missing'),
                                     '--markdown-output', str(markdown)], cwd=directory,
                                    capture_output=True, text=True, encoding='utf-8', timeout=15)
            self.assertEqual(result.returncode, 1)
            self.assertIsNone(json.loads(result.stdout)['analysis'])
            self.assertIn('实验未完整完成', markdown.read_text(encoding='utf-8'))

    def test_both_output_paths_protect_sources_and_reject_each_others_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'grid.md'
            source_alias = Path(directory) / 'source.md'
            os.link(ROOT / 'data/texts.csv', source_alias)
            same_a, same_b = Path(directory) / 'same.json', Path(directory) / 'same.md'
            same_a.write_text('preserved', encoding='utf-8')
            os.link(same_a, same_b)
            command = [sys.executable, str(ROOT / 'scripts/run_classification_grid.py'),
                       '--data-dir', str(ROOT / 'data')]
            scenarios = [
                ['--markdown-output', str(ROOT / 'data/output.md')],
                ['--markdown-output', str(source_alias)],
                ['--output', str(source_alias)],
                ['--output', str(target), '--markdown-output', str(target)],
                ['--output', str(same_a), '--markdown-output', str(same_b)],
            ]
            for args in scenarios:
                with self.subTest(args=args):
                    result = subprocess.run([*command, *args], cwd=directory, capture_output=True,
                                            text=True, encoding='utf-8', timeout=15)
                    self.assertEqual(result.returncode, 2)
            self.assertEqual(same_a.read_text(encoding='utf-8'), 'preserved')
            self.assertEqual(source_alias.read_bytes(), (ROOT / 'data/texts.csv').read_bytes())


if __name__ == '__main__':
    unittest.main()
