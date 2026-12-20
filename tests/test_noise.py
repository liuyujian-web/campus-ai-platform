"""Hand-calculated noise profiles and read-only command-line regression tests."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ml.noise import analyze_noise
from ml.quality import SCHEMAS


ROOT = Path(__file__).resolve().parents[1]


class NoiseAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.runtime = tempfile.TemporaryDirectory()
        self.addCleanup(self.runtime.cleanup)
        self.directory = Path(self.runtime.name) / 'data'
        self.directory.mkdir()
        values = {
            'users': [
                ('u0001', '20', '计算学院', 'web', '0', '1'),
                ('u0002', '21', '计算学院', 'ios', '1', '2'),
                ('u0003', '22', '计算学院', 'web', '1', '2'),
            ],
            'items': [('i0001', '资料', '课程资料', 'u0001', '0'),
                      ('i0002', '活动', '社团活动', 'u0002', '1')],
            'social': [],
            'interactions': [
                ('u0001', 'i0001', '2026-03-02 09:00:00', '9', 'web', 'click', '10', '1'),
                ('u0001', 'i0002', '2026-03-02 10:00:00', '10', 'web', 'collect', '20', '0'),
                ('u0002', 'i0001', '2026-03-02 10:00:00', '10', 'ios', 'click', '30', '1'),
            ],
            'texts': [
                ('t0001', '相同正文', 'normal', 'groupA'),
                ('t0002', '相同正文', 'normal', 'groupA'),
                ('t0003', '相同正文', 'ad', 'groupB'),
                ('t0004', '另一个正文', 'abuse', 'groupA'),
                ('t0005', '另一个正文', 'privacy', 'groupA'),
                ('t0006', '独立正文', 'normal', 'groupB'),
            ],
            'context': [('u0001', 'i0001', '9', 'web', '0'),
                        ('u0001', 'i0002', '10', 'web', '0'),
                        ('u0002', 'i0001', '10', 'ios', '0')],
        }
        self.rows = {table: [dict(zip(SCHEMAS[table], row)) for row in rows]
                     for table, rows in values.items()}
        self.write()

    def write(self):
        for table, rows in self.rows.items():
            with (self.directory / f'{table}.csv').open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=SCHEMAS[table])
                writer.writeheader()
                writer.writerows(rows)

    def snapshot(self):
        return {path.name: path.read_bytes() for path in self.directory.iterdir()}

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, str(ROOT / 'scripts' / 'analyze_noise.py'),
             '--data-dir', str(self.directory), *map(str, args)],
            cwd=self.runtime.name, capture_output=True, text=True, encoding='utf-8', timeout=15,
        )

    def test_marker_cohorts_and_coverage_are_hand_calculated(self):
        report = analyze_noise(self.directory)
        self.assertEqual(report['status'], 'pass')
        stats = report['analysis']['interactions']
        self.assertAlmostEqual(stats['marked_rate'], 2 / 3)
        self.assertEqual(stats['cohorts']['all'], {
            'rows': 3, 'active_users': 2, 'active_items': 2,
            'users_without_interactions': 1, 'items_without_interactions': 0,
            'dwell_sec': {'min': 10, 'max': 30, 'mean': 20, 'median': 20},
        })
        self.assertEqual(stats['cohorts']['marked']['dwell_sec'],
                         {'min': 10, 'max': 30, 'mean': 20, 'median': 20})
        self.assertEqual(stats['cohorts']['unmarked']['active_users'], 1)
        self.assertEqual(stats['cohorts']['unmarked']['users_without_interactions'], 2)
        self.assertEqual(stats['hypothetical_drop_marked'], {
            'removed_rows': 2, 'retained_rate': 1 / 3,
            'new_users_without_interactions': 1, 'new_items_without_interactions': 1,
        })

    def test_breakdowns_partition_rows_and_use_group_denominators(self):
        stats = analyze_noise(self.directory)['analysis']['interactions']
        for key in ('by_action', 'by_device', 'by_hour', 'by_category'):
            with self.subTest(key=key):
                self.assertEqual(sum(group['rows'] for group in stats[key].values()), 3)
                self.assertEqual(sum(group['marked'] for group in stats[key].values()), 2)
                self.assertEqual(sum(group['unmarked'] for group in stats[key].values()), 1)
        self.assertEqual(stats['by_action']['click']['marked_rate'], 1)
        self.assertEqual(stats['by_action']['collect']['marked_rate'], 0)
        self.assertEqual(stats['by_device']['web']['marked_rate'], 0.5)
        self.assertEqual(stats['by_hour']['10']['marked_rate'], 0.5)
        self.assertEqual(stats['by_category']['课程资料']['marked'], 2)

    def test_text_conflicts_and_minimum_disagreements(self):
        stats = analyze_noise(self.directory)['analysis']['texts']
        self.assertEqual(stats['by_source']['groupB'], {
            'rows': 2, 'share': 1 / 3, 'label_counts': {'ad': 1, 'normal': 1}})
        duplicates = stats['exact_duplicates']
        self.assertEqual(duplicates['unique_texts'], 3)
        self.assertEqual(duplicates['repeated_groups'], 2)
        self.assertEqual(duplicates['duplicate_rows_beyond_first'], 3)
        self.assertEqual(duplicates['conflicting_groups'], 2)
        self.assertEqual(duplicates['rows_in_conflicting_groups'], 5)
        self.assertEqual(duplicates['minimum_disagreements_with_one_label_per_exact_text'], 2)
        self.assertAlmostEqual(duplicates['minimum_disagreement_rate'], 2 / 6)
        self.assertEqual(duplicates['conflict_examples'][0], {
            'text_ids': ['t0001', 't0002', 't0003'], 'rows': 3,
            'label_counts': {'ad': 1, 'normal': 2}})

    def test_same_label_duplicates_and_distinct_whitespace_are_not_conflicts(self):
        self.rows['texts'] = [
            {'text_id': 't0001', 'text': '正文', 'label': 'normal', 'label_source': 'groupA'},
            {'text_id': 't0002', 'text': '正文', 'label': 'normal', 'label_source': 'groupB'},
            {'text_id': 't0003', 'text': '正文 ', 'label': 'ad', 'label_source': 'groupA'},
        ]
        self.write()
        stats = analyze_noise(self.directory)['analysis']['texts']['exact_duplicates']
        self.assertEqual(stats['unique_texts'], 2)
        self.assertEqual(stats['conflicting_groups'], 0)
        self.assertEqual(stats['minimum_disagreement_rate'], 0)

    def test_empty_cohorts_use_null_not_fake_zero_summaries(self):
        for marker, empty in [('0', 'marked'), ('1', 'unmarked')]:
            with self.subTest(marker=marker):
                for row in self.rows['interactions']:
                    row['is_noise'] = marker
                self.write()
                report = analyze_noise(self.directory)
                self.assertTrue(report['ok'])
                stats = report['analysis']['interactions']
                self.assertEqual(stats['cohorts'][empty]['rows'], 0)
                self.assertEqual(stats['cohorts'][empty]['dwell_sec'],
                                 {'min': None, 'max': None, 'mean': None, 'median': None})
                self.assertEqual(stats['marked_rate'], int(marker))
                if marker == '1':
                    self.assertEqual(stats['hypothetical_drop_marked']['new_users_without_interactions'], 2)
                    self.assertEqual(stats['hypothetical_drop_marked']['new_items_without_interactions'], 2)

    def test_numeric_marker_spelling_is_handled_consistently(self):
        self.rows['interactions'][0]['is_noise'] = '+01'
        self.write()
        self.assertAlmostEqual(analyze_noise(self.directory)['analysis']['interactions']['marked_rate'], 2 / 3)

    def test_invalid_data_suppresses_analysis_but_retains_diagnostics(self):
        for table, column, value in [('interactions', 'is_noise', '2'),
                                     ('interactions', 'item_id', 'unknown'),
                                     ('texts', 'label', 'unknown')]:
            with self.subTest(table=table, column=column):
                old = self.rows[table][0][column]
                self.rows[table][0][column] = value
                self.write()
                report = analyze_noise(self.directory)
                self.assertFalse(report['ok'])
                self.assertIsNone(report['analysis'])
                self.assertTrue(report['quality']['issues'])
                self.rows[table][0][column] = old
        self.rows['interactions'] = []
        self.rows['context'] = []
        self.write()
        self.assertIsNone(analyze_noise(self.directory)['analysis'])

    def test_quality_warning_does_not_block_analysis(self):
        self.rows['context'][0]['is_weekend'] = '1'
        self.write()
        report = analyze_noise(self.directory)
        self.assertTrue(report['ok'])
        self.assertEqual(report['status'], 'warn')
        self.assertEqual(report['quality']['summary']['warning_count'], 1)
        self.assertIsNotNone(report['analysis'])

    def test_report_is_deterministic_private_and_input_unchanged(self):
        before = self.snapshot()
        first = analyze_noise(self.directory)
        self.assertEqual(first, analyze_noise(self.directory))
        self.assertEqual(before, self.snapshot())
        self.assertEqual(first['input_sha256'], {
            name: hashlib.sha256(payload).hexdigest() for name, payload in before.items()})
        rendered = json.dumps(first, ensure_ascii=False, allow_nan=False)
        self.assertNotIn('相同正文', rendered)
        self.assertNotIn(str(self.directory), rendered)
        self.rows['texts'][0]['text'] += '变化'
        self.write()
        changed = analyze_noise(self.directory)
        self.assertNotEqual(first['input_sha256']['texts.csv'], changed['input_sha256']['texts.csv'])

    def test_conflict_examples_are_bounded_and_order_independent(self):
        self.rows['texts'] = [
            {'text_id': f't{index * 6 + repeat:04d}', 'text': f'正文{index}',
             'label': 'normal' if repeat < 3 else 'ad', 'label_source': 'groupA'}
            for index in range(10) for repeat in range(6)]
        self.write()
        stats = analyze_noise(self.directory)['analysis']['texts']
        self.assertEqual(stats['exact_duplicates']['conflicting_groups'], 10)
        self.assertEqual(len(stats['exact_duplicates']['conflict_examples']), 5)
        self.assertTrue(all(len(group['text_ids']) == 5
                            for group in stats['exact_duplicates']['conflict_examples']))
        for rows in self.rows.values():
            rows.reverse()
        self.write()
        self.assertEqual(stats, analyze_noise(self.directory)['analysis']['texts'])

    def test_cli_outputs_reproducible_json_and_preserves_inputs(self):
        target = Path(self.runtime.name) / 'reports' / 'noise.json'
        before = self.snapshot()
        first = self.cli('--output', target)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(json.loads(first.stdout), analyze_noise(self.directory))
        payload = target.read_bytes()
        self.assertEqual(payload.decode('utf-8'), first.stdout)
        self.assertEqual(self.cli('--output', target).returncode, 0)
        self.assertEqual(target.read_bytes(), payload)
        self.assertEqual(before, self.snapshot())

    def test_cli_exit_codes_for_invalid_input_and_output(self):
        (self.directory / 'texts.csv').unlink()
        result = self.cli()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIsNone(json.loads(result.stdout)['analysis'])
        self.write()
        before = self.snapshot()
        for target in (self.directory / 'texts.csv', self.directory / 'new.json'):
            result = self.cli('--output', target)
            self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(before, self.snapshot())
        target = Path(self.runtime.name) / 'alias.json'
        os.link(self.directory / 'texts.csv', target)
        self.assertEqual(self.cli('--output', target).returncode, 2)
        self.assertEqual(before, self.snapshot())
        blocker = Path(self.runtime.name) / 'file'
        blocker.write_text('blocker', encoding='utf-8')
        self.assertEqual(self.cli('--output', blocker / 'noise.json').returncode, 2)


if __name__ == '__main__':
    unittest.main()
