"""Real SQLite backup/restore with WAL, failure and no-overwrite boundaries."""
from contextlib import closing, redirect_stdout
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from app import publication_backup as B
from app.store import PublicationStore
from scripts import publication_backup as cli


class PublicationBackupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / 'runtime/live.sqlite3'
        self.store = PublicationStore(self.source)
        self.output = self.root / 'runtime/backups/snapshot.sqlite3'

    def copy(self, **kwargs):
        return B.copy_database(self.source, self.output, root=self.root, **kwargs)

    def test_empty_database_and_read_only_inspection(self):
        before = self.source.read_bytes()
        result = B.inspect_database(self.source)
        self.assertEqual(result['publication_count'], 0)
        self.assertEqual(result['content_version']['revision'], 0)
        self.assertFalse(result['source_sql_writes'])
        self.assertEqual(self.copy()['publication_count'], 0)
        self.assertEqual(self.source.read_bytes(), before)

    def test_full_unicode_sql_like_text_owner_category_timestamp_roundtrip(self):
        item = self.store.add('u0100', "😀完整原文 '; DROP TABLE publications; --\n第二行", '课程资料')
        source_bytes = self.source.read_bytes()
        result = self.copy()
        restored = self.root / 'runtime/restored/campus.sqlite3'
        B.copy_database(self.output, restored, operation='restore', root=self.root)
        reopened = PublicationStore(restored)
        self.assertEqual(reopened.list_items(), [item])
        self.assertEqual(reopened.content_version(), self.store.content_version())
        self.assertEqual(result['content_version']['database_id'], self.store.content_version()[0])
        self.assertTrue(result['logical_content_equal'])
        self.assertEqual(self.source.read_bytes(), source_bytes)
        self.assertNotIn(item['text'], json.dumps(result))

    def test_deleted_high_id_sequence_and_triggers_continue_after_restore(self):
        self.store.add('u0100', '第一条正式测试', '课程资料')
        removed = self.store.add('u0100', '将被删除的高编号', '课程资料')
        with closing(sqlite3.connect(self.source)) as connection, connection:
            connection.execute('DELETE FROM publications WHERE id=2')
        version = self.store.content_version()
        self.copy(operation='restore')
        reopened = PublicationStore(self.output)
        added = reopened.add('u0200', '恢复后的下一条内容', '社团活动')
        self.assertGreater(added['item_id'], removed['item_id'])
        self.assertEqual(reopened.content_version(), (version[0], version[1] + 1))
        self.assertEqual(self.store.content_version(), version)

    def test_committed_wal_rows_copied_without_checkpointing_writer(self):
        with closing(sqlite3.connect(self.source)) as writer:
            self.assertEqual(writer.execute('PRAGMA journal_mode=WAL').fetchone()[0], 'wal')
            writer.execute('PRAGMA wal_autocheckpoint=0')
            writer.execute("INSERT INTO publications(owner_id,text,category,created_ts) VALUES ('u0100','日志中已提交内容','课程资料',123)")
            writer.commit()
            wal = Path(str(self.source) + '-wal')
            self.assertGreater(wal.stat().st_size, 0)
            before = self.source.read_bytes(), wal.read_bytes()
            self.assertEqual(self.copy()['publication_count'], 1)
            self.assertEqual((self.source.read_bytes(), wal.read_bytes()), before)
            self.assertEqual(PublicationStore(self.output).list_items()[0]['text'], '日志中已提交内容')

    def test_uncommitted_writer_rows_are_excluded_and_rollback_preserves_source(self):
        with closing(sqlite3.connect(self.source)) as writer:
            writer.execute('PRAGMA journal_mode=WAL')
            writer.execute("INSERT INTO publications(owner_id,text,category,created_ts) VALUES ('u0100','未提交不能恢复','课程资料',0)")
            self.assertEqual(self.copy()['publication_count'], 0)
            writer.rollback()
        self.assertEqual(self.store.count(), 0)
        self.assertEqual(PublicationStore(self.output).count(), 0)

    def test_source_snapshot_stays_pinned_when_another_writer_commits(self):
        original = B._snapshot
        calls = []
        def snapshot(connection):
            result = original(connection)
            calls.append(1)
            if len(calls) == 1:
                self.store.add('u0100', '快照建立后提交', '课程资料')
            return result
        with closing(sqlite3.connect(self.source)) as writer:
            writer.execute('PRAGMA journal_mode=WAL')
            with patch.object(B, '_snapshot', side_effect=snapshot):
                self.assertEqual(self.copy()['publication_count'], 0)
        self.assertEqual(self.store.count(), 1)
        self.assertEqual(PublicationStore(self.output).count(), 0)

    def test_existing_output_source_alias_and_hardlink_are_never_overwritten(self):
        self.output.parent.mkdir()
        self.output.write_bytes(b'KEEP-EXISTING')
        for target in (self.output, self.source):
            with self.assertRaises(B.BackupError):
                B.copy_database(self.source, target, root=self.root)
        self.assertEqual(self.output.read_bytes(), b'KEEP-EXISTING')
        alias = self.root / 'runtime/alias.sqlite3'
        alias.hardlink_to(self.source)
        before = self.source.read_bytes()
        with self.assertRaises(B.BackupError):
            B.copy_database(self.source, alias, root=self.root)
        self.assertEqual(self.source.read_bytes(), before)

    def test_outside_source_tree_and_wrong_suffix_outputs_are_refused(self):
        for target in (self.root / 'data/oops.sqlite3', self.root / 'runtime/../outside.sqlite3',
                       self.root / 'runtime/backup.json'):
            with self.assertRaises(B.BackupError):
                B.copy_database(self.source, target, root=self.root)
            self.assertFalse(target.exists())

    def test_linked_parent_is_rejected_before_output_creation(self):
        original = Path.is_symlink
        parent = self.root / 'runtime/backups'
        with patch.object(Path, 'is_symlink', lambda p: p == parent or original(p)):
            with self.assertRaises(B.BackupError):
                self.copy()
        self.assertFalse(self.output.exists())

    def test_missing_invalid_legacy_and_missing_trigger_sources_do_not_migrate(self):
        missing = self.root / 'missing.sqlite3'
        with self.assertRaises(B.BackupError):
            B.inspect_database(missing)
        self.assertFalse(missing.exists())
        invalid = self.root / 'bad.sqlite3'
        invalid.write_bytes(b'not a database')
        with self.assertRaises(sqlite3.Error):
            B.inspect_database(invalid)
        legacy = self.root / 'legacy.sqlite3'
        with closing(sqlite3.connect(legacy)) as connection, connection:
            connection.execute('CREATE TABLE publications (id INTEGER PRIMARY KEY, text TEXT)')
        before = legacy.read_bytes()
        with self.assertRaises(B.BackupError):
            B.copy_database(legacy, self.output, root=self.root)
        self.assertEqual(legacy.read_bytes(), before)
        self.assertFalse(self.output.exists())
        with closing(sqlite3.connect(self.source)) as connection, connection:
            connection.execute('DROP TRIGGER publications_revision_insert')
        with self.assertRaises(B.BackupError):
            self.copy()
        self.assertFalse(self.output.exists())

    def test_output_race_is_refused_by_exclusive_creation(self):
        original = B._snapshot
        def snapshot(connection):
            result = original(connection)
            self.output.parent.mkdir(parents=True)
            self.output.write_bytes(b'RACE-KEEP')
            return result
        with patch.object(B, '_snapshot', side_effect=snapshot), self.assertRaises(FileExistsError):
            self.copy()
        self.assertEqual(self.output.read_bytes(), b'RACE-KEEP')

    def test_verification_mismatch_is_failure_and_source_not_modified(self):
        original = B._snapshot
        calls = []
        def snapshot(connection):
            result = original(connection)
            calls.append(1)
            if len(calls) == 2:
                result['sequence'] = [('wrong',)]
            return result
        before = self.source.read_bytes()
        with patch.object(B, '_snapshot', side_effect=snapshot), self.assertRaises(B.BackupError):
            self.copy()
        self.assertEqual(self.source.read_bytes(), before)
        self.assertTrue(self.output.exists())  # New failed output is retained, never silently reused.

    def test_cli_failure_is_redacted_and_success_contains_no_body(self):
        with patch.object(cli, 'inspect_database', side_effect=sqlite3.DatabaseError('PRIVATE body/path')):
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(cli.main(['inspect', '--source', 'private.sqlite3']), 1)
            self.assertNotIn('PRIVATE', output.getvalue())
        self.store.add('u0100', '不能打印的正文PRIVATE', '课程资料')
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(['inspect', '--source', str(self.source)]), 0)
        self.assertNotIn('PRIVATE', output.getvalue())
        self.assertEqual(json.loads(output.getvalue())['publication_count'], 1)

    def test_copy_budget_failure_keeps_source_and_does_not_claim_success(self):
        before = self.source.read_bytes()
        with patch.object(B.time, 'monotonic', side_effect=[0, 11]), self.assertRaises(B.BackupError):
            self.copy()
        self.assertEqual(self.source.read_bytes(), before)

    def test_real_cli_backup_and_restore_into_new_project_runtime_files(self):
        item = self.store.add('u0100', '完整命令恢复核对', '课程资料')
        runtime = B.ROOT / 'runtime'
        runtime.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='backup-cli-', dir=runtime) as directory:
            backup = Path(directory) / '备份 #1.sqlite3'
            restored = Path(directory) / '恢复 #2.sqlite3'
            for operation, source, target in (('backup', self.source, backup), ('restore', backup, restored)):
                result = subprocess.run([sys.executable, str(B.ROOT / 'scripts/publication_backup.py'), operation,
                                         '--source', str(source), '--output', str(target)],
                                        cwd=self.root, capture_output=True, text=True, encoding='utf-8', timeout=15)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(json.loads(result.stdout)['logical_content_equal'])
            self.assertEqual(PublicationStore(restored).list_items(), [item])

    def test_real_cli_inspect_external_cwd_missing_source_and_restore_no_overwrite(self):
        script = B.ROOT / 'scripts/publication_backup.py'
        self.store.add('u0100', '真实命令检查内容', '课程资料')
        result = subprocess.run([sys.executable, str(script), 'inspect', '--source', str(self.source)],
                                cwd=self.root, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['publication_count'], 1)
        result = subprocess.run([sys.executable, str(script), 'restore', '--source', str(self.source),
                                 '--output', str(self.source)], cwd=self.root, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 1)
        result = subprocess.run([sys.executable, str(script), 'inspect', '--source', str(self.root / 'missing')],
                                cwd=self.root, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 1)
        self.assertFalse((self.root / 'missing').exists())


if __name__ == '__main__':
    unittest.main()
