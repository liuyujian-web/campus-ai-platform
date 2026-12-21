"""Calendar boundaries, feature contracts and seeded generator reproduction."""
from copy import deepcopy
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from ml.context import FEATURE_NAMES, analyze_context, build_context, build_context_features
from ml.quality import SCHEMAS, check_data


ROOT = Path(__file__).resolve().parents[1]


def event(ts='2026-03-06 23:00:00', device='web', **changes):
    row = {'user_id': 'u0001', 'item_id': 'i0001', 'ts': ts,
           'hour': str(datetime.strptime(ts, '%Y-%m-%d %H:%M:%S').hour), 'device': device}
    return dict(row, **changes)


class ContextFeatureTests(unittest.TestCase):
    def test_weekend_boundaries_and_late_weekday_are_calendar_based(self):
        times = ['2026-03-06 23:00:00', '2026-03-07 00:00:00',
                 '2026-03-08 23:00:00', '2026-03-09 00:00:00',
                 '2026-03-02 18:00:00']
        self.assertEqual([row['is_weekend'] for row in build_context([event(ts) for ts in times])],
                         [0, 1, 1, 0, 0])

    def test_leap_day_year_and_month_boundaries(self):
        times = ['2024-02-29 12:00:00', '2024-03-01 12:00:00',
                 '2022-12-31 23:00:00', '2023-01-01 00:00:00', '2023-01-02 00:00:00']
        self.assertEqual([row['is_weekend'] for row in build_context([event(ts) for ts in times])],
                         [0, 0, 1, 1, 0])

    def test_generator_accepts_ints_loader_accepts_strings_and_order_preserved(self):
        rows = [event(item_id='i0002'), event('2026-03-07 00:00:00')]
        rows[0]['hour'] = 23
        context = build_context(rows)
        self.assertEqual([row['item_id'] for row in context], ['i0002', 'i0001'])
        strings = [{key: str(value) for key, value in row.items()} for row in context]
        np.testing.assert_array_equal(build_context_features(rows, context),
                                      build_context_features(rows, strings))

    def test_cyclic_hour_and_fixed_device_column_order(self):
        rows = [event(f'2026-03-02 {hour:02d}:00:00', device)
                for hour, device in zip((0, 6, 12, 18), ('android', 'ios', 'web', 'web'))]
        features = build_context_features(rows, build_context(rows))
        self.assertEqual(FEATURE_NAMES, ('hour_sin', 'hour_cos', 'is_weekend',
                                         'device_android', 'device_ios', 'device_web'))
        self.assertEqual(features.dtype, np.float32)
        np.testing.assert_allclose(features[:, :2], [[0, 1], [1, 0], [0, -1], [-1, 0]], atol=1e-6)
        np.testing.assert_array_equal(features[:, 2], [0, 0, 0, 0])
        np.testing.assert_array_equal(features[:, 3:], [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]])

    def test_midnight_hours_are_close_on_circle(self):
        rows = [event(f'2026-03-02 {hour:02d}:00:00') for hour in (23, 0, 12)]
        matrix = build_context_features(rows, build_context(rows))
        self.assertLess(np.linalg.norm(matrix[0, :2] - matrix[1, :2]),
                        np.linalg.norm(matrix[1, :2] - matrix[2, :2]))

    def test_outcome_fields_never_enter_features_and_inputs_unchanged(self):
        rows = [event(action='click', dwell_sec='10', is_noise='0', label='normal')]
        original = deepcopy(rows)
        contexts = build_context(rows)
        before = deepcopy(contexts)
        features = build_context_features(rows, contexts)
        self.assertEqual(rows, original)
        self.assertEqual(contexts, before)
        rows[0].update(action='collect', dwell_sec='999', is_noise='1', label='ad')
        np.testing.assert_array_equal(features, build_context_features(rows, contexts))

    def test_features_do_not_depend_on_other_rows_or_fit_on_split(self):
        rows = [event(), event('2026-03-07 00:00:00', 'android')]
        context = build_context(rows)
        full = build_context_features(rows, context)
        np.testing.assert_array_equal(full[[1]], build_context_features(rows[1:], context[1:]))
        self.assertEqual(full[1, 2], 1)

    def test_empty_features_preserve_two_dimensional_shape(self):
        self.assertEqual(build_context([]), [])
        matrix = build_context_features([], [])
        self.assertEqual(matrix.shape, (0, 6))
        self.assertEqual(matrix.dtype, np.float32)

    def test_invalid_events_fail_with_record_location(self):
        for key, value in [('ts', '2026-02-30 23:00:00'), ('ts', '2026-3-6 23:00:00'),
                           ('ts', '2026-03-06T23:00:00Z'), ('ts', None),
                           ('hour', '22'), ('hour', '24'), ('hour', 23.0), ('hour', True),
                           ('device', 'unknown'), ('user_id', ''), ('item_id', None)]:
            with self.subTest(key=key, value=value):
                row = event()
                row[key] = value
                with self.assertRaisesRegex(ValueError, 'record 2'):
                    build_context([row])
        row = event()
        del row['ts']
        with self.assertRaises(ValueError):
            build_context([row])

    def test_feature_validation_rejects_alignment_calendar_and_invalid_numbers(self):
        rows = [event()]
        for key, value in [('user_id', 'other'), ('item_id', 'other'), ('device', 'android'),
                           ('hour', '22'), ('hour', '1.5'), ('is_weekend', '1'),
                           ('is_weekend', '2'), ('is_weekend', False)]:
            with self.subTest(key=key, value=value):
                context = build_context(rows)
                context[0][key] = value
                with self.assertRaisesRegex(ValueError, 'record 2'):
                    build_context_features(rows, context)
        with self.assertRaises(ValueError):
            build_context_features(rows, [])
        context = build_context(rows)
        del context[0]['hour']
        with self.assertRaises(ValueError):
            build_context_features(rows, context)

    def test_report_matches_calendar_and_saved_output(self):
        report = analyze_context(ROOT / 'data')
        self.assertEqual(report['status'], 'pass')
        stats = report['analysis']
        self.assertEqual(stats['legacy_hour_rule_disagreements'], 2110)
        self.assertEqual(stats['rows'], 5290)
        self.assertEqual(stats['features']['shape'], [5290, 6])
        self.assertEqual(stats['weekday_rows'] + stats['weekend_rows'], 5290)
        for key in ('calendar_weekday_counts', 'hour_counts', 'device_counts'):
            self.assertEqual(sum(stats[key].values()), 5290)
        self.assertEqual(report, json.loads((ROOT / 'reports/context.json').read_text(encoding='utf-8')))
        self.assertNotIn(str(ROOT), json.dumps(report))


class ContextGeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.runtime.cleanup)
        cls.directory = Path(cls.runtime.name) / 'data'
        result = subprocess.run(
            [sys.executable, str(ROOT / 'scripts/gen_data.py'), '--out', str(cls.directory)],
            cwd=cls.runtime.name, capture_output=True, text=True, encoding='utf-8', timeout=60)
        if result.returncode:
            raise AssertionError(result.stderr)

    def test_seeded_generation_matches_all_six_tables(self):
        for table in SCHEMAS:
            with self.subTest(table=table):
                def read(directory):
                    with (directory / f'{table}.csv').open(encoding='utf-8', newline='') as stream:
                        return list(csv.DictReader(stream))
                self.assertEqual(read(self.directory), read(ROOT / 'data'))
        self.assertEqual(check_data(self.directory)['status'], 'pass')

    def test_context_cli_is_read_only_and_repeatable(self):
        before = {path: path.read_bytes() for path in self.directory.iterdir()}
        output = Path(self.runtime.name) / 'context.json'
        command = [sys.executable, str(ROOT / 'scripts/analyze_context.py'),
                   '--data-dir', str(self.directory), '--output', str(output)]
        result = subprocess.run(command, cwd=self.runtime.name, capture_output=True,
                                text=True, encoding='utf-8', timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), analyze_context(self.directory))
        self.assertEqual(result.stdout, output.read_text(encoding='utf-8'))
        self.assertEqual(before, {path: path.read_bytes() for path in before})

    def test_invalid_context_does_not_produce_feature_summary(self):
        with tempfile.TemporaryDirectory() as target:
            directory = Path(target)
            for table in SCHEMAS:
                shutil.copyfile(self.directory / f'{table}.csv', directory / f'{table}.csv')
            path = directory / 'context.csv'
            with path.open(encoding='utf-8', newline='') as stream:
                rows = list(csv.DictReader(stream))
            rows[0]['is_weekend'] = str(1 - int(rows[0]['is_weekend']))
            with path.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=SCHEMAS['context'])
                writer.writeheader()
                writer.writerows(rows)
            report = analyze_context(directory)
            self.assertFalse(report['ok'])
            self.assertIsNone(report['analysis'])
            self.assertEqual(report['quality']['status'], 'warn')

    def test_missing_data_produces_diagnostics(self):
        report = analyze_context(self.directory / 'missing')
        self.assertFalse(report['ok'])
        self.assertIsNone(report['analysis'])
        self.assertEqual(report['quality']['summary']['error_count'], 6)


if __name__ == '__main__':
    unittest.main()
