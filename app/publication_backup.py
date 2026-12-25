"""SQLite snapshot copies of the current publication schema, never in-place restore."""
from contextlib import closing
import os
from pathlib import Path
import re
import sqlite3
import time


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'publication_snapshot_copy_v1'


class BackupError(ValueError):
    """Use controlled CLI messages, never print stored text or SQLite errors."""


def _not_linked(path):
    for part in (path, *path.parents):
        if part.is_symlink() or getattr(part, 'is_junction', lambda: False)():
            raise BackupError('Linked paths are not supported.')


def _source(path):
    raw = Path(path).absolute()
    _not_linked(raw)
    if not raw.is_file():
        raise BackupError('Source must already exist.')
    return raw.resolve()


def _destination(path, root):
    raw = Path(path).absolute()
    _not_linked(raw)
    target = raw.resolve()
    runtime = root / 'runtime'
    if (target.exists() or target.suffix != '.sqlite3' or not target.is_relative_to(runtime)
            or target == runtime):
        raise BackupError('Output must be a new .sqlite3 file inside project runtime/.')
    return target


def _read_only(path):
    connection = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=10)
    connection.execute('PRAGMA query_only=ON')
    return connection


def _snapshot(connection):
    if connection.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
        raise BackupError('Database integrity check failed.')
    columns = [row[1] for row in connection.execute('PRAGMA table_info(publications)')]
    if columns != ['id', 'owner_id', 'text', 'category', 'created_ts']:
        raise BackupError('Expected current publication schema.')
    versions = connection.execute(
        'SELECT singleton,database_id,revision FROM publication_revision').fetchall()
    if (len(versions) != 1 or versions[0][0] != 1 or not isinstance(versions[0][1], str)
            or re.fullmatch('[0-9a-f]{32}', versions[0][1]) is None
            or type(versions[0][2]) is not int or versions[0][2] < 0):
        raise BackupError('Expected current content version metadata.')
    triggers = {row[0] for row in connection.execute(
        "SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='publications'")}
    if not {f'publications_revision_{action}' for action in ('insert', 'update', 'delete')} <= triggers:
        raise BackupError('Expected content revision triggers.')
    rows = connection.execute(
        'SELECT id,owner_id,text,category,created_ts FROM publications ORDER BY id').fetchall()
    sequence = connection.execute("SELECT seq FROM sqlite_sequence WHERE name='publications'").fetchall()
    schema = connection.execute(
        'SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY type,name').fetchall()
    return {'version': versions[0][1:], 'rows': rows, 'sequence': sequence, 'schema': schema}


def _summary(snapshot):
    return {'protocol': PROTOCOL, 'status': 'verified', 'publication_count': len(snapshot['rows']),
            'content_version': {'database_id': snapshot['version'][0], 'revision': snapshot['version'][1]},
            'source_sql_writes': False}


def inspect_database(source):
    """Read without creating/migrating a source, never return publication text."""
    path = _source(source)
    with closing(_read_only(path)) as connection:
        connection.execute('BEGIN')
        result = _summary(_snapshot(connection))
    return dict(result, operation='inspect')


def copy_database(source, output, *, operation='backup', root=ROOT):
    """Backup and restore both copy to NEW files, with one pinned source snapshot."""
    if operation not in ('backup', 'restore'):
        raise BackupError('Unknown operation.')
    path = _source(source)
    target = _destination(output, Path(root).resolve())
    with closing(_read_only(path)) as connection:
        connection.execute('BEGIN')
        before = _snapshot(connection)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation also refuses an output that appeared after validation.
        descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(descriptor)
        deadline = time.monotonic() + 10

        def progress(status, remaining, total):
            if time.monotonic() > deadline:
                raise BackupError('Copy wait budget exceeded.')

        with closing(sqlite3.connect(target, timeout=10)) as destination:
            connection.backup(destination, pages=128, progress=progress, sleep=.05)
        with closing(_read_only(target)) as copied:
            copied.execute('BEGIN')
            after = _snapshot(copied)
        if before != after:
            raise BackupError('Copied logical content does not match source snapshot.')
    return dict(_summary(after), operation=operation, logical_content_equal=True,
                output_policy='new_file_only')
