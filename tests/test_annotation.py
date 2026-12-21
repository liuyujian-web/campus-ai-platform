"""Agreement formulas use hand-built annotations, never reported as human work."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ml.annotation import AnnotationError, FIELDS, LABELS, evaluate_batch, make_plan, prepare_batch


ROOT = Path(__file__).resolve().parents[1]


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.runtime = tempfile.TemporaryDirectory()
        self.addCleanup(self.runtime.cleanup)
        self.root = Path(self.runtime.name)
        self.source_dir = self.root / 'data'
        self.source_dir.mkdir()
        self.source = self.source_dir / 'texts.csv'
        self.rows = [
            {'text_id': f't{i:04d}', 'text': f'合成测试正文 {i}',
             'label': LABELS[i % 4], 'label_source': 'groupA' if i % 2 else 'groupB'}
            for i in range(1, 9)]
        self.write(self.source, ('text_id', 'text', 'label', 'label_source'), self.rows)
        self.batch = self.root / 'batch'
        self.plan = prepare_batch(self.source, self.batch, size=8)
        self.manifest = self.batch / 'manifest.json'
        self.a = self.batch / 'annotator_a.csv'
        self.b = self.batch / 'annotator_b.csv'

    def write(self, path, fields, rows):
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def read(self, path):
        with path.open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))

    def fill(self, a_labels, b_labels):
        for path, labels in ((self.a, a_labels), (self.b, b_labels)):
            rows = self.read(path)
            values = dict(zip(sorted(row['text_id'] for row in rows), labels))
            for row in rows:
                row['label'] = values[row['text_id']]
            self.write(path, FIELDS, rows)

    def evaluate(self, **overrides):
        options = dict(texts_path=self.source, manifest_path=self.manifest,
                       a_path=self.a, b_path=self.b, annotator_a='test-a', annotator_b='test-b')
        options.update(overrides)
        return evaluate_batch(**options)

    def cli(self, *args):
        return subprocess.run([sys.executable, str(ROOT / 'scripts/annotations.py'), *map(str, args)],
                              cwd=self.root, capture_output=True, text=True, encoding='utf-8', timeout=10)

    def evaluate_args(self):
        return ['evaluate', '--texts', self.source, '--manifest', self.manifest,
                '--a', self.a, '--b', self.b, '--annotator-a', 'test-a', '--annotator-b', 'test-b']

    def test_blank_batch_reports_pending_without_scores(self):
        report = self.evaluate()
        self.assertEqual(report['status'], 'needs_annotations')
        self.assertEqual(report['coverage'], {'completed_a': 0, 'completed_b': 0, 'paired': 0})
        self.assertIsNone(report['metrics'])

    def test_partial_labels_cannot_produce_cherry_picked_metrics(self):
        self.fill(['normal'] * 8, ['normal'] * 7 + [''])
        report = self.evaluate()
        self.assertTrue(report['ok'])
        self.assertEqual(report['coverage']['paired'], 7)
        self.assertIsNone(report['metrics'])

    def test_hand_calculated_positive_kappa(self):
        self.fill(['normal'] * 4 + ['ad'] * 4,
                  ['normal'] * 3 + ['ad', 'normal'] + ['ad'] * 3)
        result = self.evaluate()
        self.assertEqual(result['status'], 'complete')
        metrics = result['metrics']
        self.assertEqual(metrics['agreements'], 6)
        self.assertEqual(metrics['observed_agreement'], 0.75)
        self.assertEqual(metrics['expected_agreement'], 0.5)
        self.assertEqual(metrics['cohen_kappa'], 0.5)
        self.assertEqual(metrics['confusion_matrix'], [[3, 1, 0, 0], [1, 3, 0, 0],
                                                      [0, 0, 0, 0], [0, 0, 0, 0]])
        self.assertEqual(metrics['disagreement_text_ids'], ['t0004', 't0005'])

    def test_zero_negative_and_perfect_kappa(self):
        a = ['normal'] * 4 + ['ad'] * 4
        for b, expected in [
            (['normal', 'ad'] * 4, 0),
            (['ad'] * 4 + ['normal'] * 4, -1),
            (a, 1),
        ]:
            with self.subTest(expected=expected):
                self.fill(a, b)
                self.assertEqual(self.evaluate()['metrics']['cohen_kappa'], expected)

    def test_single_class_agreement_has_undefined_kappa(self):
        self.fill(['normal'] * 8, ['normal'] * 8)
        metrics = self.evaluate()['metrics']
        self.assertEqual(metrics['observed_agreement'], 1)
        self.assertIsNone(metrics['cohen_kappa'])
        self.assertIsNotNone(metrics['kappa_undefined_reason'])
        self.assertNotIn('NaN', json.dumps(metrics, allow_nan=False))

    def test_four_class_asymmetric_marginals_and_rater_swap(self):
        a = ['normal'] * 4 + ['ad'] * 2 + ['abuse', 'privacy']
        b = ['normal'] * 3 + ['ad'] * 2 + ['abuse'] * 2 + ['privacy']
        self.fill(a, b)
        first = self.evaluate()['metrics']
        # 6/8 observed; expected (4*3 + 2*2 + 1*2 + 1*1)/64 = 19/64.
        self.assertEqual(first['expected_agreement'], 19 / 64)
        self.assertAlmostEqual(first['cohen_kappa'], 29 / 45)
        self.fill(b, a)
        swapped = self.evaluate()['metrics']
        self.assertEqual(first['cohen_kappa'], swapped['cohen_kappa'])
        self.assertEqual(first['confusion_matrix'], [list(row) for row in zip(*swapped['confusion_matrix'])])

    def test_task_rows_can_be_reordered(self):
        self.fill(list(LABELS) * 2, list(LABELS) * 2)
        before = self.evaluate()['metrics']
        self.write(self.b, FIELDS, list(reversed(self.read(self.b))))
        self.assertEqual(self.evaluate()['metrics'], before)

    def test_source_bom_and_record_line_endings_do_not_invalidate_batch(self):
        original, tasks = make_plan(self.source, 8)
        payload = self.source.read_bytes().decode('utf-8-sig').replace('\r\n', '\n')
        self.source.write_bytes(payload.encode('utf-8'))
        plan, portable_tasks = make_plan(self.source, 8)
        self.assertEqual(original, plan)
        self.assertEqual(tasks, portable_tasks)
        self.assertEqual(self.evaluate()['status'], 'needs_annotations')

    def test_rejects_missing_unknown_duplicate_and_altered_task_rows(self):
        original = self.read(self.a)
        for kind in ('missing', 'unknown', 'duplicate', 'text', 'hash', 'label'):
            with self.subTest(kind=kind):
                rows = [dict(row) for row in original]
                if kind == 'missing':
                    rows.pop()
                elif kind == 'unknown':
                    rows[0]['text_id'] = 'unknown'
                elif kind == 'duplicate':
                    rows.append(rows[0])
                else:
                    field = {'text': 'text', 'hash': 'text_sha256', 'label': 'label'}[kind]
                    rows[0][field] = 'invalid'
                self.write(self.a, FIELDS, rows)
                with self.assertRaises(AnnotationError):
                    self.evaluate()

    def test_invalid_csv_headers_width_encoding_and_quoting(self):
        for payload in (b'text_id,label\nx,normal\n', b'\xff',
                        b'"unterminated', ','.join(FIELDS).encode() + b'\nx\n',
                        ','.join((*FIELDS, 'label')).encode() + b'\n'):
            with self.subTest(payload=payload):
                self.a.write_bytes(payload)
                with self.assertRaises(AnnotationError):
                    self.evaluate()

    def test_rejects_same_annotator_and_same_file_alias(self):
        for a, b in (('', 'x'), ('x', ' '), ('Person', ' person ')):
            with self.subTest(a=a, b=b):
                with self.assertRaises(AnnotationError):
                    self.evaluate(annotator_a=a, annotator_b=b)
        with self.assertRaises(AnnotationError):
            self.evaluate(b_path=self.a)
        alias = self.root / 'alias.csv'
        os.link(self.a, alias)
        with self.assertRaises(AnnotationError):
            self.evaluate(b_path=alias)

    def test_rejects_changed_source_or_manifest(self):
        source = self.source.read_bytes()
        self.rows[0]['text'] += '变更'
        self.write(self.source, ('text_id', 'text', 'label', 'label_source'), self.rows)
        with self.assertRaises(AnnotationError):
            self.evaluate()
        self.source.write_bytes(source)
        for payload in ('[]', '{"size": true, "seed": 1}', '{"size": 2}', 'invalid',
                        json.dumps(dict(self.plan, source_rows=999))):
            with self.subTest(payload=payload):
                self.manifest.write_text(payload, encoding='utf-8')
                with self.assertRaises(AnnotationError):
                    self.evaluate()

    def test_prepare_deduplicates_exact_text_and_withholds_old_labels(self):
        self.rows.append(dict(self.rows[0], text_id='t9999'))
        self.write(self.source, ('text_id', 'text', 'label', 'label_source'), self.rows)
        plan, tasks = make_plan(self.source, 8)
        self.assertEqual(plan['source_rows'], 9)
        self.assertEqual(plan['unique_exact_texts'], 8)
        self.assertNotIn('t9999', {task['text_id'] for task in tasks})
        self.assertTrue(all(task['label'] == '' and set(task) == set(FIELDS) for task in tasks))
        self.assertEqual(plan, make_plan(self.source, 8)[0])
        self.assertNotEqual(plan['tasks'], make_plan(self.source, 8, seed=1)[0]['tasks'])
        # Source row order does not change sampled task identity/order.
        self.rows.reverse()
        self.write(self.source, ('text_id', 'text', 'label', 'label_source'), self.rows)
        self.assertEqual(tasks, make_plan(self.source, 8)[1])

    def test_prepare_rejects_bad_size_source_and_existing_directory(self):
        for size in (0, -1, 9, True):
            with self.subTest(size=size):
                with self.assertRaises(AnnotationError):
                    make_plan(self.source, size)
        with self.assertRaises(AnnotationError):
            prepare_batch(self.source, self.batch, 8)
        with self.assertRaises(AnnotationError):
            prepare_batch(self.source, self.source_dir / 'tasks', 8)
        self.rows.append(self.rows[0])
        self.write(self.source, ('text_id', 'text', 'label', 'label_source'), self.rows)
        with self.assertRaises(AnnotationError):
            make_plan(self.source, 8)

    def test_one_task_is_supported_and_multiline_text_preserved(self):
        self.rows[0]['text'] = '第一行,\n第二行 "引号"'
        self.rows = self.rows[:1]
        self.write(self.source, ('text_id', 'text', 'label', 'label_source'), self.rows)
        plan, tasks = make_plan(self.source, 1)
        self.assertEqual(tasks[0]['text'], self.rows[0]['text'])
        self.assertEqual(plan['size'], 1)

    def test_evaluation_is_deterministic_read_only_and_hides_text(self):
        before = {path: path.read_bytes() for path in (self.source, self.manifest, self.a, self.b)}
        first = self.evaluate()
        self.assertEqual(first, self.evaluate())
        self.assertEqual(before, {path: path.read_bytes() for path in before})
        rendered = json.dumps(first, ensure_ascii=False)
        self.assertNotIn('合成测试正文', rendered)
        self.assertNotIn(str(self.root), rendered)

    def test_cli_prepare_pending_and_evaluate_exit_codes(self):
        result = self.cli('prepare', '--texts', self.source, '--out-dir', self.root / 'new', '--size', '2')
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIsNone(json.loads(result.stdout)['metrics'])
        output = self.root / 'reports' / 'agreement.json'
        result = self.cli(*self.evaluate_args(), '--output', output)
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertEqual(json.loads(output.read_text(encoding='utf-8')), self.evaluate())
        self.fill(list(LABELS) * 2, list(LABELS) * 2)
        result = self.cli(*self.evaluate_args(), '--output', output)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['metrics']['cohen_kappa'], 1)
        self.a.unlink()
        result = self.cli(*self.evaluate_args())
        self.assertEqual(result.returncode, 1)
        self.assertIsNone(json.loads(result.stdout)['metrics'])
        self.assertEqual(self.cli('prepare').returncode, 2)

    def test_cli_protects_inputs_and_handles_output_failure(self):
        before = {path: path.read_bytes() for path in (self.source, self.manifest, self.a, self.b)}
        alias = self.root / 'alias.json'
        os.link(self.a, alias)
        for output in (self.source, self.a, self.manifest, alias, self.source_dir / 'new.json'):
            with self.subTest(output=output):
                result = self.cli(*self.evaluate_args(), '--output', output)
                self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(before, {path: path.read_bytes() for path in before})
        blocker = self.root / 'file'
        blocker.write_text('blocker', encoding='utf-8')
        self.assertEqual(self.cli(*self.evaluate_args(), '--output', blocker / 'report.json').returncode, 1)


if __name__ == '__main__':
    unittest.main()
