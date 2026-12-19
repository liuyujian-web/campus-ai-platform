"""Persist approved online posts without modifying the experiment CSV files."""
from contextlib import contextmanager
from pathlib import Path
import sqlite3
import time


class PublicationStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS publications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    owner_id TEXT NOT NULL,
                    text TEXT NOT NULL CHECK(length(trim(text)) BETWEEN 4 AND 2000),
                    category TEXT NOT NULL,
                    created_ts REAL NOT NULL
                )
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
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM publications ORDER BY id DESC",
            ).fetchall()
        return [self._item(row) for row in rows]

    def count(self):
        with self._connection() as connection:
            return connection.execute("SELECT COUNT(*) FROM publications").fetchone()[0]
