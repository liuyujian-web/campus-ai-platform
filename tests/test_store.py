from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import tempfile
import unittest

from app.store import PublicationStore


class PublicationStoreTests(unittest.TestCase):
    def setUp(self):
        self.runtime = tempfile.TemporaryDirectory()
        self.addCleanup(self.runtime.cleanup)
        self.path = Path(self.runtime.name) / "nested" / "posts.sqlite3"
        self.store = PublicationStore(self.path)

    def test_reopen_preserves_full_text_and_owner(self):
        text = "学习交流 " + "文" * 100 + "'; DROP TABLE publications; --"
        item = self.store.add("u0100", text, "课程资料")
        reloaded = PublicationStore(self.path).list_items()
        self.assertEqual(reloaded, [item])
        self.assertEqual(item["text"], text)
        self.assertEqual(item["title"], text[:60])
        self.assertEqual(item["owner_id"], "u0100")
        self.assertEqual(self.store.count(), 1)

    def test_concurrent_writers_have_unique_ids(self):
        def add(index):
            return PublicationStore(self.path).add("u0100", f"并发发布测试 {index}", "社群动态")
        with ThreadPoolExecutor(max_workers=4) as pool:
            items = list(pool.map(add, range(12)))
        self.assertEqual(self.store.count(), 12)
        self.assertEqual(self.store.content_version()[1],12)
        self.assertEqual(len({item["item_id"] for item in items}), 12)
        ids = [item["item_id"] for item in self.store.list_items()]
        self.assertEqual(ids, sorted(ids, reverse=True))

    def test_failed_transaction_does_not_insert(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.add("u0100", "", "社群动态")
        self.assertEqual(self.store.count(), 0)
        self.store.add("u0100", "失败后仍可正常发布", "社群动态")
        self.assertEqual(self.store.count(), 1)
