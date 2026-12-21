"""Group isolation, reproducibility and validation-only model selection."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ml import train
from ml.data import load_all
from ml.text_features import LABELS
from ml.text_split import PARTITIONS, describe_text_split, split_text_groups
from ml.text_split_report import analyze_text_split


ROOT = Path(__file__).resolve().parents[1]


def sample_rows(groups=15):
    return [{'text_id': f't{group:03d}-{copy}', 'text': f'正文{group}',
             'label': LABELS[(group + copy) % 4], 'label_source': f'group{copy}'}
            for group in range(groups) for copy in range(group % 3 + 1)]


def fixed_partitions():
    return {part: [{'text_id': f'{part}{index}', 'text': prefix + str(index), 'label': label}
                   for index, label in enumerate(LABELS)]
            for part, prefix in zip(PARTITIONS, ('训', '验', '测'))}


class GroupSplitTests(unittest.TestCase):
    def test_every_id_once_and_all_pairs_disjoint_even_with_conflicting_labels(self):
        rows = sample_rows()
        before = deepcopy(rows)
        split = split_text_groups(iter(rows))
        self.assertEqual(rows, before)
        ids = [row['text_id'] for part in split.values() for row in part]
        self.assertCountEqual(ids, [row['text_id'] for row in rows])
        audit = describe_text_split(split)
        self.assertEqual(set(audit['shared_exact_texts'].values()), {0})
        self.assertEqual([audit['partitions'][part]['groups'] for part in PARTITIONS], [9, 3, 3])
        self.assertGreater(sum(part['conflicting_groups'] for part in audit['partitions'].values()), 0)
        for text in {row['text'] for row in rows}:
            self.assertEqual(sum(any(row['text'] == text for row in part) for part in split.values()), 1)

    def test_seed_and_input_order_reproducibility(self):
        rows = sample_rows(30)
        first = split_text_groups(rows)
        self.assertEqual(first, split_text_groups(reversed(rows)))
        self.assertEqual(first, split_text_groups(rows, seed=7))
        self.assertNotEqual(first, split_text_groups(rows, seed=8))

    def test_labels_and_sources_do_not_influence_assignment(self):
        rows = sample_rows()
        changed = [{**row, 'label': 'normal', 'label_source': 'changed'} for row in rows]
        before = describe_text_split(split_text_groups(rows))
        after = describe_text_split(split_text_groups(changed))
        for part in PARTITIONS:
            self.assertEqual(before['partitions'][part]['text_ids'],
                             after['partitions'][part]['text_ids'])

    def test_group_proportions_and_small_dataset_rounding(self):
        for size, expected in ((3, [1, 1, 1]), (7, [5, 1, 1]), (15, [9, 3, 3])):
            with self.subTest(size=size):
                split = split_text_groups(sample_rows(size))
                self.assertEqual([len({r['text'] for r in split[part]}) for part in PARTITIONS], expected)
        split = split_text_groups(sample_rows(20), validation_ratio=0.1, test_ratio=0.3)
        self.assertEqual([len({r['text'] for r in split[part]}) for part in PARTITIONS], [12, 2, 6])

    def test_verbatim_grouping_preserves_case_spaces_and_unicode(self):
        strings = ['A', 'a', 'a ', 'a\n', 'é', 'e\u0301']
        rows = [{'text_id': str(i), 'text': text, 'label': 'normal'} for i, text in enumerate(strings)]
        audit = describe_text_split(split_text_groups(rows))
        self.assertEqual(sum(p['groups'] for p in audit['partitions'].values()), len(strings))

    def test_invalid_ratios_and_seeds_fail_explicitly(self):
        options = [{'validation_ratio': value} for value in (0, -1, 1, True, '0.2', None, float('nan'), float('inf'))]
        options += [{'test_ratio': value} for value in (0, -1, 1, True, float('nan'))]
        options += [{'validation_ratio': 0.5, 'test_ratio': 0.5}]
        options += [{'seed': value} for value in (-1, True, 1.5, '7', None)]
        for kwargs in options:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                split_text_groups(sample_rows(), **kwargs)

    def test_invalid_rows_and_too_few_groups_are_rejected(self):
        for rows in ([], sample_rows(1), sample_rows(2), [None],
                     [{'text_id': '1', 'text': '甲', 'label': 'other'}],
                     [{'text_id': '1', 'text': None, 'label': 'normal'}],
                     [{'text_id': '', 'text': '甲', 'label': 'normal'}],
                     [{'text_id': '1', 'text': '', 'label': 'normal'}],
                     [{'text_id': '1', 'text': '甲'}],
                     sample_rows() + [sample_rows()[0]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                split_text_groups(rows)

    def test_repository_assignment_has_zero_overlap_and_all_four_labels(self):
        rows = load_all(ROOT / 'data')['texts']
        split = split_text_groups(rows)
        audit = describe_text_split(split)
        self.assertEqual(sum(p['rows'] for p in audit['partitions'].values()), 900)
        self.assertEqual(sum(p['groups'] for p in audit['partitions'].values()), 121)
        self.assertEqual(set(audit['shared_exact_texts'].values()), {0})
        self.assertEqual([p['missing_labels'] for p in audit['partitions'].values()], [[], [], []])

    def test_saved_report_is_reproducible_without_training_models(self):
        with patch.dict(train.SV.MODELS, {name: None for name in train.SV.MODELS}):
            report = analyze_text_split(ROOT / 'data')
        self.assertEqual(report, analyze_text_split(ROOT / 'data'))
        self.assertEqual(report, json.loads((ROOT / 'reports/text_split.json').read_text(encoding='utf-8')))
        self.assertTrue(report['ok'])
        self.assertEqual(report['status'], 'warn')  # unresolved stored-label conflicts
        self.assertEqual(set(report['analysis']['shared_exact_texts'].values()), {0})
        self.assertEqual(report['analysis']['features']['fit_scope'], 'training rows only')

    def test_cli_valid_and_invalid_sources_and_output_protection(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, str(ROOT / 'scripts/analyze_text_split.py')]
            output = Path(directory) / 'report.json'
            result = subprocess.run([*command, '--data-dir', str(ROOT / 'data'), '--output', str(output)],
                                    cwd=directory, capture_output=True, text=True, encoding='utf-8', timeout=15)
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


class ValidationSelectionTests(unittest.TestCase):
    def run_experiment(self, partitions):
        events = []
        class Model:
            def __init__(self, **params):
                self.params = params

            def fit(self, x, y):
                events.append(('fit', x.copy()))
                self.width = x.shape[1]
                return self

            def predict(self, x):
                if x.shape[1] != self.width:
                    raise AssertionError('Feature columns changed.')
                events.append(('predict', x.copy()))
                # Two tied correct KNN candidates: deterministic first-candidate tie break.
                return np.arange(4) if self.params.get('k') in (3, 5) else np.zeros(4, dtype=int)

        with patch.object(train, 'split_text_groups', return_value=partitions), \
                patch.dict(train.SV.MODELS, {name: Model for name in train.SV.MODELS}), \
                patch.object(train, '_dump') as dump, patch.object(train, '_md'):
            returned = train.run_supervised({'texts': sum(partitions.values(), [])})
        self.assertEqual(dump.call_args.args[0], 'supervised_grouped')
        return dump.call_args.args[1], events, returned

    def test_validation_selects_before_only_four_test_predictions_and_no_refit(self):
        report, events, rows = self.run_experiment(fixed_partitions())
        self.assertEqual(len(rows), 13)
        self.assertEqual(report['selection']['selected_model'], 'knn')
        self.assertEqual(report['selection']['selected_params'], {'k': 3})
        knn = next(row for row in report['selected_models'] if row['model'] == 'knn')
        self.assertEqual(knn['params'], {'k': 3})
        self.assertFalse(report['selection']['refit'])
        self.assertEqual([event[0] for event in events], ['fit', 'predict'] * 13 + ['predict'] * 4)
        self.assertEqual(len(report['selected_models']), 4)
        self.assertTrue(all('test' not in row for row in report['validation_grid']))
        # Val/test-only characters are excluded from the vocabulary and leave the
        # same numeric suffix features, while training also contains 训 n-grams.
        train_x, validation_x = events[0][1], events[1][1]
        self.assertGreater(np.count_nonzero(train_x), np.count_nonzero(validation_x))
        np.testing.assert_array_equal(validation_x, events[-1][1])

    def test_changing_test_texts_and_labels_cannot_change_any_selection(self):
        partitions = fixed_partitions()
        before, _, _ = self.run_experiment(partitions)
        changed = deepcopy(partitions)
        for i, row in enumerate(changed['test']):
            row['text'] = '另' * 20 + str(i)
            row['label'] = LABELS[(i + 1) % 4]
        after, _, _ = self.run_experiment(changed)
        self.assertEqual(before['selection'], after['selection'])
        for left, right in zip(before['validation_grid'], after['validation_grid']):
            self.assertEqual({k: v for k, v in left.items() if k != 'sec'},
                             {k: v for k, v in right.items() if k != 'sec'})
        self.assertNotEqual(before['selected_models'][1]['test'], after['selected_models'][1]['test'])

    def test_unrounded_scores_control_selection(self):
        scores = [{'accuracy': 0.8, 'macro_f1': 0.800001 + i * 0.000001} for i in range(13)]
        scores += [{'accuracy': 0, 'macro_f1': 0}] * 4
        with patch.object(train, 'metrics', side_effect=scores):
            report, _, _ = self.run_experiment(fixed_partitions())
        self.assertEqual(report['selection']['selected_model'], 'tree')
        self.assertEqual(report['selection']['selected_params'], {'max_depth': 10})
        self.assertEqual(report['selected_models'][1]['params'], {'k': 9})

    def test_accuracy_breaks_f1_ties_before_candidate_order(self):
        scores = [{'accuracy': 0.1, 'macro_f1': 0.5}] * 13
        scores[7] = {'accuracy': 0.9, 'macro_f1': 0.5}
        scores += [{'accuracy': 1, 'macro_f1': 1}] * 4
        with patch.object(train, 'metrics', side_effect=scores):
            report, _, _ = self.run_experiment(fixed_partitions())
        self.assertEqual(report['selection']['selected_model'], 'knn')
        self.assertEqual(report['selection']['selected_params'], {'k': 5})

    def test_macro_f1_uses_all_four_fixed_classes(self):
        scores = train.metrics(np.array([0, 0]), np.array([0, 0]), classes=range(4), digits=None)
        self.assertEqual(scores, {'accuracy': 1, 'macro_f1': 0.25})
        # Existing LLM metric behavior is preserved unless fixed classes are requested.
        self.assertEqual(train.metrics(np.array([0]), np.array([0]))['macro_f1'], 1)

    def test_missing_class_fails_before_model_fit_or_report_write(self):
        partitions = fixed_partitions()
        partitions['validation'][0]['label'] = 'normal'
        with patch.object(train, 'split_text_groups', return_value=partitions), \
                patch.dict(train.SV.MODELS, {'logreg': None}), \
                patch.object(train, '_dump') as dump, self.assertRaises(ValueError):
            train.run_supervised({'texts': []})
        dump.assert_not_called()

    def test_actual_four_model_training_writes_new_reports_and_preserves_legacy(self):
        with tempfile.TemporaryDirectory() as directory:
            legacy_json = Path(directory) / 'supervised.json'
            legacy_md = Path(directory) / 'supervised.md'
            legacy_json.write_text('{"historical":true}', encoding='utf-8')
            legacy_md.write_text('historical baseline\n', encoding='utf-8')
            with patch.object(train, 'REPORT_DIR', directory):
                rows = train.run_supervised(load_all(ROOT / 'data'))
            self.assertEqual(len(rows), 13)
            report = json.loads((Path(directory) / 'supervised_grouped.json').read_text(encoding='utf-8'))
            self.assertEqual((report['n_train'], report['n_validation'], report['n_test']), (538, 225, 137))
            self.assertEqual(set(report['split']['shared_exact_texts'].values()), {0})
            self.assertEqual(len(report['selected_models']), 4)
            self.assertEqual(report['optimizers']['logreg']['version'], 'mean_cross_entropy_l2_v1')
            self.assertFalse(report['optimizers']['logreg']['bias_regularized'])
            self.assertEqual(report['split']['partitions'],
                             analyze_text_split(ROOT / 'data')['analysis']['partitions'])
            expected = max(report['validation_grid'], key=lambda row:
                           (row['validation']['macro_f1'], row['validation']['accuracy']))
            self.assertEqual(report['selection']['selected_model'], expected['model'])
            self.assertEqual(report['selection']['selected_params'], expected['params'])
            for row in report['selected_models']:
                for part in ('validation', 'test'):
                    self.assertTrue(all(0 <= value <= 1 for value in row[part].values()))
            self.assertTrue((Path(directory) / 'supervised_grouped.md').exists())
            self.assertEqual(legacy_json.read_text(encoding='utf-8'), '{"historical":true}')
            self.assertEqual(legacy_md.read_text(encoding='utf-8'), 'historical baseline\n')


if __name__ == '__main__':
    unittest.main()
