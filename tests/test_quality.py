'''Offline data validation tests with isolated, deliberately damaged CSVs.'''
from copy import deepcopy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ml.quality import SCHEMAS, check_data


ROOT = Path(__file__).resolve().parents[1]


class DataQualityTests(unittest.TestCase):
    def setUp(self):
        self.runtime = tempfile.TemporaryDirectory()
        self.addCleanup(self.runtime.cleanup)
        self.data_dir = Path(self.runtime.name) / 'data'
        self.data_dir.mkdir()
        values = {
            'users': [('u0001', '20', '计算学院', 'web', '0', '1'),
                      ('u0002', '21', '人文学院', 'ios', '1', '2')],
            'items': [('i0001', '自习', '课程资料', 'u0001', '0'),
                      ('i0002', '活动', '社团活动', 'u0002', '1')],
            'social': [('u0001', 'u0002', '0.5')],
            'interactions': [('u0001', 'i0001', '2026-03-01 18:00:00', '18', 'web', 'click', '5', '1'),
                             ('u0002', 'i0002', '2026-03-02 09:00:00', '9', 'ios', 'collect', '0', '0')],
            'texts': [('t0001', '一起自习', 'normal', 'groupA'),
                      ('t0002', '合成示例', 'ad', 'groupB'),
                      ('t0003', '合成示例', 'abuse', 'groupA'),
                      ('t0004', '合成隐私示例', 'privacy', 'groupA')],
            'context': [('u0001', 'i0001', '18', 'web', '1'),
                        ('u0002', 'i0002', '9', 'ios', '0')],
        }
        self.initial = {table: [dict(zip(SCHEMAS[table], row)) for row in rows]
                        for table, rows in values.items()}
        self.rows = deepcopy(self.initial)
        self.write_tables()

    def path(self, table):
        return self.data_dir / f'{table}.csv'

    def write_tables(self):
        for table, rows in self.rows.items():
            with self.path(table).open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=SCHEMAS[table])
                writer.writeheader()
                writer.writerows(rows)

    def issue(self, report, table, code, column=None):
        matches = [issue for issue in report['issues']
                   if issue['table'] == table and issue['code'] == code
                   and (column is None or issue['column'] == column)]
        self.assertTrue(matches, report)
        return matches[0]

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, str(ROOT / 'scripts' / 'check_data.py'),
             '--data-dir', str(self.data_dir), *map(str, args)],
            cwd=self.runtime.name, capture_output=True, text=True, encoding='utf-8', timeout=10,
        )

    def test_valid_data_is_deterministic_and_unchanged(self):
        before = {path.name: path.read_bytes() for path in self.data_dir.iterdir()}
        report = check_data(self.data_dir)
        self.assertEqual(report, check_data(self.data_dir))
        self.assertTrue(report['ok'])
        self.assertEqual(report['status'], 'pass')
        self.assertEqual(report['summary'], {'error_count': 0, 'warning_count': 0})
        self.assertEqual(report['statistics']['noise_marked_interactions'], 1)
        self.assertEqual(report['statistics']['duplicate_text_rows'], 1)
        self.assertEqual(report['statistics']['users_without_interactions'], 0)
        self.assertEqual(report['statistics']['label_counts']['normal'], 1)
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.data_dir.iterdir()})
        self.assertNotIn('一起自习', json.dumps(report, ensure_ascii=False))

    def test_repository_data_has_only_known_calendar_warning(self):
        report = check_data(ROOT / 'data')
        self.assertTrue(report['ok'], report)
        self.assertEqual(report['status'], 'warn')
        self.assertEqual({issue['code'] for issue in report['issues']}, {'weekend_mismatch'})
        self.assertGreater(report['statistics']['noise_marked_interactions'], 0)

    def test_missing_unreadable_or_malformed_csv(self):
        self.path('users').unlink()
        self.issue(check_data(self.data_dir), 'users', 'csv_read_error')
        for payload in (bytes([255]), b'user_id' + bytes([10, 34]) + b'unterminated'):
            with self.subTest(payload=payload):
                self.path('users').write_bytes(payload)
                self.issue(check_data(self.data_dir), 'users', 'csv_read_error')

    def test_missing_duplicate_and_empty_headers(self):
        for header, code in [('user_id', 'missing_columns'), ('', 'missing_columns'),
                             (','.join(SCHEMAS['users']) + ',age', 'duplicate_columns')]:
            with self.subTest(header=header):
                self.path('users').write_text(header + chr(10), encoding='utf-8')
                self.issue(check_data(self.data_dir), 'users', code)

    def test_extra_column_warns_without_failing(self):
        with self.path('users').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=(*SCHEMAS['users'], 'extra'))
            writer.writeheader()
            writer.writerows(self.rows['users'])
        report = check_data(self.data_dir)
        self.assertTrue(report['ok'])
        self.issue(report, 'users', 'extra_columns')

    def test_row_width_and_empty_tables(self):
        for row in ('u0001', 'u0001,20,dept,web,0,1,unexpected'):
            with self.subTest(row=row):
                self.path('users').write_text(
                    ','.join(SCHEMAS['users']) + chr(10) + row + chr(10), encoding='utf-8')
                self.issue(check_data(self.data_dir), 'users', 'row_width')
        self.rows['users'] = []
        self.write_tables()
        self.issue(check_data(self.data_dir), 'users', 'empty_table')

    def test_no_social_edges_and_cold_entities_are_valid(self):
        self.rows['social'] = []
        self.rows['interactions'].pop()
        self.rows['context'].pop()
        self.write_tables()
        report = check_data(self.data_dir)
        self.assertEqual(report['status'], 'pass')
        self.assertEqual(report['statistics']['users_without_interactions'], 1)
        self.assertEqual(report['statistics']['items_without_interactions'], 1)

    def test_duplicate_ids_and_matrix_id_gaps(self):
        for table, column in [('users', 'user_id'), ('items', 'item_id'), ('texts', 'text_id')]:
            with self.subTest(table=table):
                self.rows = deepcopy(self.initial)
                self.rows[table][1][column] = self.rows[table][0][column]
                self.write_tables()
                self.issue(check_data(self.data_dir), table, 'duplicate_key')
        for table, column, value in [('users', 'user_id', 'u0003'), ('items', 'item_id', 'i0003')]:
            with self.subTest(table=table):
                self.rows = deepcopy(self.initial)
                self.rows[table][1][column] = value
                self.write_tables()
                self.issue(check_data(self.data_dir), table, 'noncontiguous_ids')

    def test_foreign_keys(self):
        for table, column in [('items', 'owner_id'), ('social', 'src'), ('social', 'dst'),
                              ('interactions', 'user_id'), ('interactions', 'item_id'),
                              ('context', 'user_id'), ('context', 'item_id')]:
            with self.subTest(table=table, column=column):
                self.rows = deepcopy(self.initial)
                self.rows[table][0][column] = 'unknown'
                self.write_tables()
                issue = self.issue(check_data(self.data_dir), table, 'unknown_reference', column)
                self.assertEqual(issue['sample_rows'], [2])

    def test_duplicate_interactions_reversed_social_edges_and_self_edges(self):
        self.rows['interactions'].append(dict(self.rows['interactions'][0]))
        self.rows['context'].append(dict(self.rows['context'][0]))
        self.rows['social'].extend([{'src': 'u0002', 'dst': 'u0001', 'weight': '1'},
                                    {'src': 'u0001', 'dst': 'u0001', 'weight': '1'}])
        self.write_tables()
        report = check_data(self.data_dir)
        self.issue(report, 'interactions', 'duplicate_key')
        self.issue(report, 'social', 'duplicate_key')
        self.issue(report, 'social', 'self_edge')

    def test_required_fields_enums_and_integer_ranges(self):
        cases = [('texts', 'text', '  ', 'empty_value'),
                 ('users', 'age', '1.5', 'invalid_integer'),
                 ('users', 'age', '0', 'invalid_integer'),
                 ('users', 'group_id', '-1', 'invalid_integer'),
                 ('users', 'signup_day', '0', 'invalid_integer'),
                 ('items', 'created_ts', '-1', 'invalid_integer'),
                 ('interactions', 'dwell_sec', '-1', 'invalid_integer'),
                 ('interactions', 'hour', '24', 'invalid_integer'),
                 ('interactions', 'is_noise', '2', 'invalid_integer'),
                 ('context', 'is_weekend', '2', 'invalid_integer'),
                 ('users', 'device', 'unknown', 'invalid_enum'),
                 ('items', 'category', 'unknown', 'invalid_enum'),
                 ('texts', 'label', 'unknown', 'invalid_enum'),
                 ('texts', 'label_source', 'unknown', 'invalid_enum'),
                 ('interactions', 'action', 'unknown', 'invalid_enum')]
        for table, column, value, code in cases:
            with self.subTest(table=table, column=column, value=value):
                self.rows = deepcopy(self.initial)
                self.rows[table][0][column] = value
                self.write_tables()
                report = check_data(self.data_dir)
                self.assertFalse(report['ok'])
                self.issue(report, table, code, column)

    def test_social_weights_must_be_finite_and_in_range(self):
        for value in ('NaN', 'Infinity', '-Infinity', 'bad', '0', '-0.1', '1.01'):
            with self.subTest(value=value):
                self.rows['social'][0]['weight'] = value
                self.write_tables()
                self.issue(check_data(self.data_dir), 'social', 'invalid_weight')

    def test_timestamp_and_hour_consistency(self):
        for value in ('not-a-date', '2026-02-30 18:00:00', '2026-3-1 18:00:00'):
            with self.subTest(value=value):
                self.rows['interactions'][0]['ts'] = value
                self.write_tables()
                self.issue(check_data(self.data_dir), 'interactions', 'invalid_timestamp')
        self.rows = deepcopy(self.initial)
        self.rows['interactions'][0]['hour'] = '17'
        self.write_tables()
        self.issue(check_data(self.data_dir), 'interactions', 'hour_mismatch')

    def test_context_alignment_and_count(self):
        self.rows['context'].reverse()
        self.write_tables()
        issue = self.issue(check_data(self.data_dir), 'context', 'row_alignment')
        self.assertEqual(issue['count'], 2)
        for rows in ([], self.initial['context'] + [self.initial['context'][0]]):
            with self.subTest(length=len(rows)):
                self.rows['context'] = rows
                self.write_tables()
                self.issue(check_data(self.data_dir), 'context', 'row_count_mismatch')

    def test_calendar_mismatch_warns_but_does_not_rewrite_data(self):
        self.rows['context'][0]['is_weekend'] = '0'
        self.rows['context'][1]['is_weekend'] = '1'
        self.write_tables()
        before = self.path('context').read_bytes()
        report = check_data(self.data_dir)
        self.assertTrue(report['ok'])
        self.assertEqual(report['status'], 'warn')
        issue = self.issue(report, 'context', 'weekend_mismatch')
        self.assertEqual(issue['count'], 2)
        self.assertEqual(issue['severity'], 'warning')
        self.assertEqual(self.path('context').read_bytes(), before)
        self.assertEqual(self.cli().returncode, 0)

    def test_numeric_flag_spelling_cannot_bypass_semantic_checks(self):
        self.rows['interactions'][0]['is_noise'] = '01'
        self.rows['context'][0]['is_weekend'] = '+0'
        self.write_tables()
        report = check_data(self.data_dir)
        self.assertTrue(report['ok'])
        self.assertEqual(report['statistics']['noise_marked_interactions'], 1)
        self.issue(report, 'context', 'weekend_mismatch')

    def test_diagnostic_samples_are_bounded(self):
        self.rows['users'] *= 8
        for user in self.rows['users']:
            user['age'] = 'bad'
        self.write_tables()
        issue = self.issue(check_data(self.data_dir), 'users', 'invalid_integer', 'age')
        self.assertEqual(issue['count'], 16)
        self.assertEqual(issue['sample_rows'], [2, 3, 4, 5, 6])

    def test_quoted_multiline_text_and_logical_row_numbers(self):
        self.rows['texts'][0]['text'] = '第一行,' + chr(10) + '第二行'
        self.rows['texts'][1]['label'] = 'invalid'
        self.write_tables()
        report = check_data(self.data_dir)
        issue = self.issue(report, 'texts', 'invalid_enum', 'label')
        self.assertEqual(issue['sample_rows'], [3])
        self.assertEqual(report['tables']['texts']['rows'], 4)

    def test_cli_success_and_reproducible_utf8_report(self):
        target = Path(self.runtime.name) / 'reports' / 'quality.json'
        first = self.cli('--output', target)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(json.loads(first.stdout), check_data(self.data_dir))
        before = target.read_bytes()
        self.assertEqual(before.decode('utf-8'), first.stdout)
        self.assertEqual(self.cli('--output', target).returncode, 0)
        self.assertEqual(target.read_bytes(), before)

    def test_cli_data_errors_exit_one_with_json(self):
        self.rows['interactions'][0]['hour'] = '24'
        self.write_tables()
        result = self.cli()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(json.loads(result.stdout)['status'], 'fail')
        missing = self.cli('--data-dir', self.data_dir / 'missing')
        self.assertEqual(missing.returncode, 1, missing.stderr)
        self.assertEqual(len(json.loads(missing.stdout)['issues']), 6)

    def test_cli_refuses_output_inside_source_directory(self):
        before = self.path('users').read_bytes()
        result = self.cli('--output', self.path('users'))
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(self.path('users').read_bytes(), before)

    def test_cli_refuses_output_aliasing_a_source_file(self):
        alias = Path(self.runtime.name) / 'alias.json'
        try:
            os.link(self.path('users'), alias)
        except OSError as error:
            self.skipTest(f'Filesystem does not support hard links: {error}')
        before = alias.read_bytes()
        result = self.cli('--output', alias)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(self.path('users').read_bytes(), before)

    def test_cli_output_failure_exits_two(self):
        parent = Path(self.runtime.name) / 'not-a-directory'
        parent.write_text('existing file', encoding='utf-8')
        result = self.cli('--output', parent / 'quality.json')
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn('Cannot write report', result.stderr)


if __name__ == '__main__':
    unittest.main()
