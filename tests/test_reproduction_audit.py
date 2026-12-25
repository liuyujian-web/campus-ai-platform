"""Audit orchestration tests use fake subprocesses, never recursively run the suite."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from ml import reproduction_audit as A
from scripts import audit_reproduction as cli


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        for tree in (*A.TREES, 'runtime'):
            (self.root / tree).mkdir()
        for name in A.CONFIGS:
            (self.root / name).write_text('fixture', encoding='utf-8')
        for name, content in (('reports/data_quality.json', '{"ok":true}'), ('scripts/check_data.py', '# fixture'),
                              ('tests/test_quality.py', '# fixture'), ('data/users.csv', 'user_id\nu0001\n')):
            (self.root / name).write_text(content, encoding='utf-8')
        self.catalog = patch.object(A, 'CATALOG', (A.Evidence('quality', ('reports/data_quality.json',),
                                                            'scripts/check_data.py', ('tests/test_quality.py',)),))
        self.catalog.start()
        self.addCleanup(self.catalog.stop)
        self.target = self.root / 'runtime/audit'
        self.calls = []

    def executor(self, command, *, cwd, env):
        self.calls.append((command, cwd, env))
        if command[1:] == ['scripts/check_data.py']:
            return subprocess.CompletedProcess(command, 0, b'{"ok":true}', b'')
        if command[1:3] == ['-m', 'unittest']:
            return subprocess.CompletedProcess(command, 0, b'', b'Ran 123 tests in 1.0s\n\nOK\n')
        return subprocess.CompletedProcess(command, 0, b'OK', b'')

    def run_audit(self, **kwargs):
        return A.run_audit(self.target, root=self.root, executor=self.executor, **kwargs)

    def test_inventory_default_never_executes_or_claims_regression(self):
        report = self.run_audit()
        self.assertEqual(self.calls, [])
        self.assertEqual(report['status'], 'inventory_only')
        self.assertFalse(report['regression_verified'])
        self.assertFalse(report['delivery_approved'])
        self.assertEqual(report['inputs_before'], report['inputs_after'])
        self.assertEqual(report, json.loads((self.target / 'report.json').read_text(encoding='utf-8')))

    def test_full_fixed_denominator_environment_isolation_and_portable_commands(self):
        with patch.dict(os.environ, {'LLM_BACKEND': 'cloud', 'LLM_API_KEY': 'PRIVATE-KEY',
                                    'LLM_BASE_URL': 'https://private.invalid', 'CAMPUS_DB_PATH': 'private-db'}):
            report = self.run_audit(run_tests=True)
        self.assertEqual(report['status'], 'passed')
        self.assertEqual(report['check_summary'], {'planned': 5, 'executed': 5, 'passed': 5})
        self.assertEqual(report['checks'][1]['test_count'], 123)
        self.assertFalse(report['delivery_approved'])
        for _, cwd, env in self.calls:
            self.assertEqual(cwd, self.root)
            self.assertEqual(env['LLM_BACKEND'], 'mock')
            self.assertNotIn('LLM_API_KEY', env)
            self.assertNotIn('LLM_BASE_URL', env)
            self.assertNotEqual(env['CAMPUS_DB_PATH'], 'private-db')
        self.assertEqual(report['checks'][0]['command'][0], 'python')
        self.assertNotIn('PRIVATE-KEY', json.dumps(report))

    def test_failed_check_does_not_stop_later_checks_or_keep_raw_exception_output(self):
        def execute(command, **kwargs):
            result = self.executor(command, **kwargs)
            if command[1:3] == ['-m', 'unittest']:
                return subprocess.CompletedProcess(command, 1, b'PRIVATE-OUTPUT', b'PRIVATE-TRACE')
            return result
        report = A.run_audit(self.target, root=self.root, run_tests=True, executor=execute)
        self.assertEqual(report['status'], 'failed')
        self.assertEqual(report['check_summary'], {'planned': 5, 'executed': 5, 'passed': 4})
        self.assertEqual(report['checks'][-1]['status'], 'passed')
        self.assertNotIn('PRIVATE-', json.dumps(report))

    def test_missing_executable_timeout_and_malformed_quality_are_safe_failures(self):
        for error, reason in ((FileNotFoundError('PRIVATE'), 'check_unavailable_or_invalid_output'),
                              (subprocess.TimeoutExpired('PRIVATE', 1), 'check_timeout')):
            def execute(*args, **kwargs):
                raise error
            row = A.check_job('frontend_security', ['node', 'test.cjs'], self.root, {}, execute)
            self.assertEqual(row['status'], 'failed')
            self.assertEqual(row['reason'], reason)
            self.assertNotIn('PRIVATE', json.dumps(row))
        row = A.check_job('data_quality', ['python'], self.root, {},
                          lambda *a, **k: subprocess.CompletedProcess([], 0, b'not-json', b''))
        self.assertEqual(row['status'], 'failed')

    def test_python_zero_missing_summary_skips_and_expected_failures_are_not_passes(self):
        for output in (b'OK', b'Ran 0 tests in 0s\nOK\n', b'Ran 3 tests in 0s\nOK (skipped=1)\n',
                       b'Ran 3 tests in 0s\nOK (expected failures=1)\n'):
            row = A.check_job('python_suite', ['python'], self.root, {},
                              lambda *a, **k: subprocess.CompletedProcess([], 0, b'', output))
            self.assertEqual(row['status'], 'incomplete')

    def test_quality_comparison_checks_saved_report_not_just_exit_zero(self):
        row = A.check_job('data_quality', ['python'], self.root, {},
                         lambda *a, **k: subprocess.CompletedProcess([], 0, b'{"ok":false}', b''))
        self.assertEqual(row['reason'], 'quality_report_mismatch')

    def test_added_removed_and_changed_inputs_fail_even_when_checks_pass(self):
        def execute(command, **kwargs):
            if not self.calls:
                (self.root / 'data/users.csv').write_text('changed', encoding='utf-8')
                (self.root / 'app/added.py').write_text('# added', encoding='utf-8')
                (self.root / 'requirements-plots.txt').unlink()
            return self.executor(command, **kwargs)
        # Removing a required config makes the after-snapshot unreadable, not "unchanged".
        report = A.run_audit(self.target, root=self.root, run_tests=True, executor=execute)
        self.assertFalse(report['inputs_unchanged'])
        self.assertIsNone(report['inputs_after'])
        self.assertEqual(report['status'], 'failed')

    def test_changed_and_added_paths_are_reported_when_snapshot_readable(self):
        def execute(command, **kwargs):
            (self.root / 'data/users.csv').write_text('changed', encoding='utf-8')
            (self.root / 'app/added.py').write_text('# added', encoding='utf-8')
            (self.root / 'scripts/check_data.py').unlink(missing_ok=True)
            return self.executor(command, **kwargs)
        report = A.run_audit(self.target, root=self.root, run_tests=True, executor=execute)
        self.assertEqual(report['changed_paths'], ['app/added.py', 'data/users.csv', 'scripts/check_data.py'])
        self.assertEqual(report['status'], 'failed')

    def test_new_output_is_excluded_but_other_new_report_is_detected(self):
        self.target = self.root / 'reports/audit'
        report = self.run_audit()
        self.assertTrue(report['inputs_unchanged'])
        self.assertNotIn('reports/audit/report.json', report['inputs_before'])
        # A prior audit is retained as history, never used as proof of a fresh run.
        next_report = A.run_audit(self.root / 'runtime/next', root=self.root, executor=self.executor)
        self.assertEqual(next_report['status'], 'inventory_only')
        self.assertIn('reports/audit/report.json', next_report['inputs_before'])

    def test_unmapped_and_missing_catalog_files_are_explicit(self):
        (self.root / 'reports/unknown.json').write_text('{}', encoding='utf-8')
        (self.root / 'tests/test_quality.py').unlink()
        report = self.run_audit()
        self.assertEqual(report['status'], 'failed')
        self.assertEqual(report['inventory']['unmapped_reports'], ['reports/unknown.json'])
        self.assertEqual(report['inventory']['groups'][0]['missing'], ['tests/test_quality.py'])

    def test_output_must_be_new_direct_project_runtime_or_reports_child(self):
        existing = self.root / 'reports/existing'
        existing.mkdir()
        sentinel = existing / 'sentinel'
        sentinel.write_text('keep', encoding='utf-8')
        for target in (existing, self.root / 'data/new', self.root / 'reports/existing/nested',
                       self.root / 'outside', self.root):
            with self.assertRaises(ValueError):
                A.run_audit(target, root=self.root)
        self.assertEqual(sentinel.read_text(encoding='utf-8'), 'keep')

    def test_linked_inputs_fail_before_creating_output(self):
        original = Path.is_symlink
        with patch.object(Path, 'is_symlink', lambda path: path == self.root / 'data/users.csv' or original(path)):
            with self.assertRaises(ValueError):
                self.run_audit()
        self.assertFalse(self.target.exists())

    def test_markdown_stable_after_json_roundtrip_and_states_limits(self):
        report = self.run_audit()
        text = A.audit_markdown(report)
        self.assertEqual(text, A.audit_markdown(json.loads(json.dumps(report, sort_keys=True))))
        self.assertIn('交付批准：False', text)
        self.assertIn('do not evaluate a real model', text)
        self.assertIn('SHA-256', text)


class RealCatalogTests(unittest.TestCase):
    def test_current_artifacts_have_producers_tests_and_explicit_historical_scope(self):
        snapshot = A.fingerprint(A.ROOT, A.ROOT / 'runtime/unused-audit-output')
        catalog = A.inventory(A.ROOT, snapshot)
        self.assertTrue(catalog['complete'], catalog)
        self.assertEqual(len(catalog['groups']), 28)
        history = next(row for row in catalog['groups'] if row['id'] == 'historical')
        self.assertEqual(len(history['artifacts']), 8)
        self.assertEqual(history['covered_by'], [])
        teacher = next(row for row in catalog['groups'] if row['id'] == 'teacher_reference')
        self.assertIsNone(teacher['producer'])
        self.assertEqual(len(teacher['artifacts']), 8)

    def test_cli_flags_exit_states_and_safe_error(self):
        for status, code in (('passed', 0), ('inventory_only', 0), ('failed', 1)):
            report = {'status': status, 'check_summary': {'passed': 0, 'planned': 0}, 'inputs_unchanged': True}
            with patch.object(cli, 'run_audit', return_value=report) as run, redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(['--output-dir', 'runtime/new']), code)
                self.assertFalse(run.call_args.kwargs['run_tests'])
        with patch.object(cli, 'run_audit', side_effect=OSError('PRIVATE')), redirect_stderr(io.StringIO()) as output:
            self.assertEqual(cli.main(['--output-dir', 'runtime/new', '--run-tests']), 2)
            self.assertNotIn('PRIVATE', output.getvalue())

    def test_cli_from_external_cwd_rejects_outside_directory_without_touching_it(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, str(A.ROOT / 'scripts/audit_reproduction.py'),
                                     '--output-dir', directory], cwd=directory, capture_output=True, timeout=15)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
