"""Persist approved online posts without modifying the experiment CSV files."""
from contextlib import contextmanager
from pathlib import Path
import sqlite3
import time
import uuid


class PublicationStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            # Serialize migration with other starters; metadata and triggers commit together.
            connection.execute('BEGIN IMMEDIATE')
            connection.execute("""
                CREATE TABLE IF NOT EXISTS publications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    owner_id TEXT NOT NULL,
                    text TEXT NOT NULL CHECK(length(trim(text)) BETWEEN 4 AND 2000),
                    category TEXT NOT NULL,
                    created_ts REAL NOT NULL
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS publication_revision (
                    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
                    database_id TEXT NOT NULL CHECK(length(database_id) = 32),
                    revision INTEGER NOT NULL CHECK(typeof(revision) = 'integer' AND revision >= 0)
                )
            """)
            connection.execute(
                'INSERT OR IGNORE INTO publication_revision VALUES (1, ?, 0)', (uuid.uuid4().hex,))
            for action in ('INSERT','UPDATE','DELETE'):
                connection.execute(f"""
                    CREATE TRIGGER IF NOT EXISTS publications_revision_{action.lower()}
                    AFTER {action} ON publications BEGIN
                        UPDATE publication_revision SET revision = revision + 1 WHERE singleton = 1;
                    END
                """)

    @contextmanager
    def _connection(self):
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    @staticmethod
    def _item(row):
        return {
            "item_id": f"p{row['id']:08d}",
            "owner_id": row["owner_id"],
            "title": row["text"][:60],
            "text": row["text"],
            "category": row["category"],
            "created_ts": row["created_ts"],
        }

    def add(self, owner_id, text, category):
        with self._connection() as connection:
            cursor = connection.execute(
                "INSERT INTO publications (owner_id, text, category, created_ts) "
                "VALUES (?, ?, ?, ?)",
                (owner_id, text, category, time.time()),
            )
            row = connection.execute(
                "SELECT * FROM publications WHERE id = ?", (cursor.lastrowid,),
            ).fetchone()
            return self._item(row)

    def list_items(self):
        return self.snapshot_items()[1]

    @staticmethod
    def _content_version(connection):
        row = connection.execute(
            'SELECT database_id, revision FROM publication_revision WHERE singleton = 1').fetchone()
        if row is None:
            raise sqlite3.DatabaseError('Publication revision unavailable.')
        return row['database_id'], row['revision']

    def content_version(self):
        with self._connection() as connection:
            return self._content_version(connection)

    def snapshot_items(self):
        """Read the version and rows from one explicit SQLite read transaction."""
        with self._connection() as connection:
            connection.execute('BEGIN')
            version = self._content_version(connection)
            rows = connection.execute(
                "SELECT * FROM publications ORDER BY id DESC",
            ).fetchall()
        return version, [self._item(row) for row in rows]

    def count(self):
        with self._connection() as connection:
            return connection.execute("SELECT COUNT(*) FROM publications").fetchone()[0]
