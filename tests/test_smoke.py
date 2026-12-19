"""Offline HTTP smoke tests: python -m unittest discover -s tests -v.

Each run starts and stops its own server and uses an isolated SQLite database.
"""
import csv
from contextlib import closing
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


ROOT = Path(__file__).resolve().parents[1]


class BaselineSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.runtime.cleanup)
        cls.db_path = str(Path(cls.runtime.name) / "test.sqlite3")
        cls.start_server()

    @classmethod
    def start_server(cls):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        cls.base_url = f"http://127.0.0.1:{port}"
        cls.opener = build_opener(ProxyHandler({}))
        cls.server_log = tempfile.TemporaryFile()
        cls.addClassCleanup(cls.server_log.close)
        env = dict(os.environ, LLM_BACKEND="mock", PYTHONUTF8="1",
                   CAMPUS_DB_PATH=cls.db_path)
        cls.server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app",
             "--host", "127.0.0.1", "--port", str(port)],
            cwd=ROOT, env=env, stdout=cls.server_log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        cls.addClassCleanup(cls.stop_server)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if cls.server.poll() is not None:
                break
            try:
                status, _ = cls.request("/api/stats")
                if status == 200:
                    return
            except (URLError, TimeoutError):
                pass
            time.sleep(0.1)
        cls.server_log.seek(0)
        raise RuntimeError(cls.server_log.read().decode("utf-8", errors="replace"))

    @classmethod
    def stop_server(cls):
        cls.server.terminate()
        try:
            cls.server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            cls.server.kill()
            cls.server.wait(timeout=5)

    @classmethod
    def request(cls, path, body=None):
        payload = None if body is None else json.dumps(body).encode("utf-8")
        req = Request(cls.base_url + path, data=payload,
                      headers={"Content-Type": "application/json"})
        try:
            response = cls.opener.open(req, timeout=3)
        except HTTPError as error:
            response = error
        with response:
            text = response.read().decode("utf-8")
            value = json.loads(text) if "application/json" in response.headers.get("Content-Type", "") else text
            return response.status, value

    def test_home_page(self):
        status, page = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn("<html", page.lower())

    def test_a_fresh_database_has_no_unread_for_fully_read_user(self):
        status, items = self.request("/api/recommend?user_id=u0001&k=10")
        self.assertEqual(status, 200)
        self.assertEqual(items, [])

    def test_static_page(self):
        status, page = self.request("/static/index.html")
        self.assertEqual(status, 200)
        self.assertIn("<html", page.lower())

    def test_stats(self):
        status, stats = self.request("/api/stats")
        self.assertEqual(status, 200)
        self.assertEqual(stats["users"], 320)
        self.assertGreaterEqual(stats["items"], 60)
        self.assertGreater(stats["interactions"], 0)
        self.assertEqual(stats["llm_backend"], "mock")

    def test_login(self):
        status, user = self.request("/api/login", {"user_id": "u0001"})
        self.assertEqual(status, 200)
        self.assertEqual(user["user_id"], "u0001")

    def test_unknown_login(self):
        status, _ = self.request("/api/login", {"user_id": "u9999"})
        self.assertEqual(status, 404)

    def test_recommendation_response(self):
        status, items = self.request("/api/recommend?user_id=u0100&k=10")
        self.assertEqual(status, 200)
        self.assertEqual(len(items), 10)
        self.assertEqual(len({item["item_id"] for item in items}), 10)
        for item in items:
            self.assertTrue(item["reason"])
            self.assertIsInstance(item["score"], (int, float))

    def test_recommendation_cache(self):
        path = "/api/recommend?user_id=u0001&k=5"
        self.assertEqual(self.request(path), self.request(path))
        _, stats = self.request("/api/stats")
        self.assertGreaterEqual(stats["cache_size"], 1)

    def test_unknown_recommendation_user(self):
        status, _ = self.request("/api/recommend?user_id=u9999")
        self.assertEqual(status, 404)

    def test_moderation_labels(self):
        examples = {
            "normal": "图书馆三楼自习，有人一起吗",
            "ad": "资料免费领，加微信",
            "abuse": "都搞不明白，滚出去",
            "privacy": "我把同学手机号放这了 138xxxx1234",
        }
        for label, text in examples.items():
            with self.subTest(label=label):
                status, result = self.request("/api/publish", {"user_id": "u0100", "text": text})
                self.assertEqual(status, 200)
                self.assertEqual(result["audit"]["label"], label)
                self.assertEqual(result["published"], label == "normal")

    def test_short_publish_rejected(self):
        status, _ = self.request("/api/publish", {"user_id": "u0100", "text": "短"})
        self.assertEqual(status, 422)

    def test_audit_record(self):
        text = "资料免费领，加微信"
        self.request("/api/publish", {"user_id": "u0100", "text": text})
        status, rows = self.request("/api/audit?limit=1")
        self.assertEqual(status, 200)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["text"], text)
        self.assertEqual(rows[0]["label"], "ad")

    def test_recommendations_should_be_unread(self):
        with (ROOT / "data" / "interactions.csv").open(encoding="utf-8", newline="") as stream:
            seen = {row["item_id"] for row in csv.DictReader(stream)
                    if row["user_id"] == "u0100"}
        _, items = self.request("/api/recommend?user_id=u0100&k=10")
        self.assertTrue(items)
        self.assertFalse({item["item_id"] for item in items} & seen)

    def test_recommendation_limit_validation(self):
        for k in ("0", "-1", "101", "abc"):
            with self.subTest(k=k):
                status, _ = self.request(f"/api/recommend?user_id=u0100&k={k}")
                self.assertEqual(status, 422)

    def test_recommendation_candidate_exhaustion(self):
        with (ROOT / "data" / "interactions.csv").open(encoding="utf-8", newline="") as stream:
            seen = {row["item_id"] for row in csv.DictReader(stream)
                    if row["user_id"] == "u0100"}
        status, items = self.request("/api/recommend?user_id=u0100&k=100")
        self.assertEqual(status, 200)
        _, stats = self.request("/api/stats")
        self.assertEqual(len(items), stats["items"] - len(seen))
        self.assertFalse({item["item_id"] for item in items} & seen)

    def test_recommendations_for_user_without_candidates(self):
        with (ROOT / "data" / "interactions.csv").open(encoding="utf-8", newline="") as stream:
            seen = {row["item_id"] for row in csv.DictReader(stream)
                    if row["user_id"] == "u0001"}
        self.assertEqual(len(seen), 60)
        status, items = self.request("/api/recommend?user_id=u0001&k=10")
        self.assertEqual(status, 200)
        # All 60 baseline items were read; only new online posts are eligible.
        self.assertTrue(all(item["item_id"].startswith("p") for item in items))

    def test_cold_user_has_deterministic_tie_order(self):
        status, items = self.request("/api/recommend?user_id=u0320&k=10")
        self.assertEqual(status, 200)
        baseline_ids = [item["item_id"] for item in items if item["item_id"].startswith("i")]
        self.assertEqual(baseline_ids, sorted(baseline_ids))
        self.assertEqual(self.request("/api/recommend?user_id=u0320&k=9")[1], items[:9])

    def test_published_content_should_enter_pool(self):
        _, before = self.request("/api/stats")
        _, result = self.request("/api/publish", {
            "user_id": "u0100", "text": "图书馆三楼自习，有人一起吗"})
        self.assertTrue(result["published"])
        _, after = self.request("/api/stats")
        self.assertEqual(after["items"], before["items"] + 1)
        _, items = self.request("/api/recommend?user_id=u0001&k=100")
        self.assertIn(result["item_id"], {item["item_id"] for item in items})
        post = next(item for item in items if item["item_id"] == result["item_id"])
        self.assertIn("尚无交互记录", post["reason"])
        self.assertEqual(post["score"], 0.0)

    def test_publish_invalid_payloads(self):
        examples = [
            {}, {"text": "图书馆一起自习"},
            {"user_id": "u0100", "text": 12345},
            {"user_id": "u0100", "text": None},
            {"user_id": "u0100", "text": "     "},
            {"user_id": "u0100", "text": "字" * 2001},
            {"user_id": "u0100", "text": "图书馆一起自习", "category": "invalid"},
        ]
        for body in examples:
            with self.subTest(body_keys=list(body)):
                status, _ = self.request("/api/publish", body)
                self.assertEqual(status, 422)
        status, _ = self.request("/api/publish", {"user_id": "u9999", "text": "图书馆一起自习"})
        self.assertEqual(status, 404)

    def test_rejected_publication_does_not_enter_pool(self):
        _, before = self.request("/api/stats")
        status, result = self.request("/api/publish", {
            "user_id": "u0100", "text": "资料免费领，加微信"})
        self.assertEqual(status, 200)
        self.assertFalse(result["published"])
        self.assertIsNone(result["item_id"])
        _, after = self.request("/api/stats")
        self.assertEqual(after["items"], before["items"])

    def test_publish_invalidates_recommendation_cache(self):
        path = "/api/recommend?user_id=u0001&k=100"
        _, before = self.request(path)
        status, result = self.request("/api/publish", {
            "user_id": "u0100", "text": "今晚图书馆一起自习", "category": "社团活动"})
        self.assertEqual(status, 200)
        _, stats = self.request("/api/stats")
        self.assertEqual(stats["cache_size"], 0)
        _, after = self.request(path)
        self.assertEqual(len(after), len(before) + 1)
        self.assertEqual(after[0]["item_id"], result["item_id"])
        self.assertEqual(after[0]["category"], "社团活动")

    def test_storage_failure_does_not_report_published(self):
        self.request("/api/recommend?user_id=u0100&k=10")
        _, before = self.request("/api/stats")
        with closing(sqlite3.connect(self.db_path)) as connection:
            connection.execute("""
                CREATE TRIGGER reject_test_insert BEFORE INSERT ON publications
                BEGIN SELECT RAISE(ABORT, 'simulated write failure'); END
            """)
            connection.commit()
        try:
            status, result = self.request("/api/publish", {
                "user_id": "u0100", "text": "今晚图书馆一起自习"})
            self.assertEqual(status, 503)
            self.assertNotIn("published", result)
            _, after = self.request("/api/stats")
            self.assertEqual(after["items"], before["items"])
            self.assertEqual(after["cache_size"], before["cache_size"])
        finally:
            with closing(sqlite3.connect(self.db_path)) as connection:
                connection.execute("DROP TRIGGER reject_test_insert")
                connection.commit()

    def test_z_publication_survives_server_restart(self):
        text = "持久化验证：图书馆一起自习"
        status, result = self.request("/api/publish", {"user_id": "u0100", "text": text})
        self.assertEqual(status, 200)
        _, before = self.request("/api/stats")
        self.stop_server()
        self.start_server()
        _, after = self.request("/api/stats")
        self.assertEqual(after["items"], before["items"])
        _, items = self.request("/api/recommend?user_id=u0001&k=100")
        self.assertIn(result["item_id"], {item["item_id"] for item in items})
        _, next_result = self.request("/api/publish", {"user_id": "u0100", "text": text})
        self.assertNotEqual(next_result["item_id"], result["item_id"])


if __name__ == "__main__":
    unittest.main()
