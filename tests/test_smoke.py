"""Offline HTTP smoke tests: python -m unittest discover -s tests -v.

Each run starts and stops its own server. Expected failures document known
teacher-baseline defects; remove those decorators when the defects are fixed.
"""
import csv
import json
import os
from pathlib import Path
import socket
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
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        cls.base_url = f"http://127.0.0.1:{port}"
        cls.opener = build_opener(ProxyHandler({}))
        cls.server_log = tempfile.TemporaryFile()
        cls.addClassCleanup(cls.server_log.close)
        env = dict(os.environ, LLM_BACKEND="mock", PYTHONUTF8="1")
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

    def test_static_page(self):
        status, page = self.request("/static/index.html")
        self.assertEqual(status, 200)
        self.assertIn("<html", page.lower())

    def test_stats(self):
        status, stats = self.request("/api/stats")
        self.assertEqual(status, 200)
        self.assertEqual(stats["users"], 320)
        self.assertEqual(stats["items"], 60)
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
                status, result = self.request("/api/publish", {"text": text})
                self.assertEqual(status, 200)
                self.assertEqual(result["audit"]["label"], label)
                self.assertEqual(result["published"], label == "normal")

    def test_short_publish_rejected(self):
        status, _ = self.request("/api/publish", {"text": "短"})
        self.assertEqual(status, 400)

    def test_audit_record(self):
        text = "资料免费领，加微信"
        self.request("/api/publish", {"text": text})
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
        self.assertEqual(len(items), 60 - len(seen))
        self.assertFalse({item["item_id"] for item in items} & seen)

    def test_recommendations_for_user_without_candidates(self):
        with (ROOT / "data" / "interactions.csv").open(encoding="utf-8", newline="") as stream:
            seen = {row["item_id"] for row in csv.DictReader(stream)
                    if row["user_id"] == "u0001"}
        self.assertEqual(len(seen), 60)
        status, items = self.request("/api/recommend?user_id=u0001&k=10")
        self.assertEqual(status, 200)
        self.assertEqual(items, [])

    def test_cold_user_has_deterministic_tie_order(self):
        status, items = self.request("/api/recommend?user_id=u0320&k=10")
        self.assertEqual(status, 200)
        self.assertEqual([item["item_id"] for item in items],
                         [f"i{index:04d}" for index in range(1, 11)])

    @unittest.expectedFailure
    def test_known_issue_published_content_should_enter_pool(self):
        _, before = self.request("/api/stats")
        _, result = self.request("/api/publish", {"text": "图书馆三楼自习，有人一起吗"})
        self.assertTrue(result["published"])
        _, after = self.request("/api/stats")
        self.assertEqual(after["items"], before["items"] + 1)


if __name__ == "__main__":
    unittest.main()
