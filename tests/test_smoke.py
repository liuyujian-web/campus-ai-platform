"""Offline HTTP smoke tests: python -m unittest discover -s tests -v.

Each run starts and stops its own server and uses an isolated SQLite database.
"""
import csv
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import tempfile
from threading import Barrier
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
    def request(cls, path, body=None, method=None, *, opener=None):
        payload = body if isinstance(body, bytes) else (
            None if body is None else json.dumps(body).encode("utf-8"))
        req = Request(cls.base_url + path, data=payload,
                      headers={"Content-Type": "application/json"}, method=method)
        try:
            response = (opener or cls.opener).open(req, timeout=3)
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
        for control in ('publishBtn','recBtn','statsBtn','logsBtn','publishStatus','recStatus','logsStatus'):
            self.assertIn(f'id="{control}"',page)
        self.assertIn('<textarea id="txt"',page)
        self.assertIn('不会自动重发',page)
        self.assertIn('src="/static/recommendation_view.js"',page)
        self.assertLess(page.index('src="/static/recommendation_view.js"'),page.index('<script>'))
        self.assertIn('href="#mainContent"',page)
        self.assertIn('id="uidError"',page)
        self.assertIn('class="table-scroll" role="region"',page)
        self.assertIn('<th scope="col">',page)

    def test_a_fresh_database_has_no_unread_for_fully_read_user(self):
        status, items = self.request("/api/recommend?user_id=u0001&k=10")
        self.assertEqual(status, 200)
        self.assertEqual(items, [])

    def test_static_page(self):
        status, page = self.request("/static/index.html")
        self.assertEqual(status, 200)
        self.assertIn("<html", page.lower())

    def test_recommendation_view_static_asset(self):
        status,script=self.request('/static/recommendation_view.js')
        self.assertEqual(status,200)
        self.assertIn('const RecommendationView=',script)
        self.assertIn('查看评分依据',script)
        self.assertIn('解释明细不可用',script)
        self.assertIn('查看接口原始数值',script)
        self.assertIn('<h3 class="t">',script)

    def test_stats(self):
        status, stats = self.request("/api/stats")
        self.assertEqual(status, 200)
        self.assertEqual(stats["users"], 320)
        self.assertGreaterEqual(stats["items"], 60)
        self.assertGreater(stats["interactions"], 0)
        self.assertEqual(stats["llm_backend"], "mock")

    def test_external_process_commit_invalidates_live_http_cache(self):
        query='/api/recommend?user_id=u0001&k=100'
        status,before=self.request(query)
        self.assertEqual(status,200)
        _,first_stats=self.request('/api/stats')
        text='独立进程写库验证缓存内容版本'
        result=subprocess.run(
            [sys.executable,'-c',
             'from app.store import PublicationStore; import sys; print(PublicationStore(sys.argv[1]).add("u0100",sys.argv[2],"课程资料")["item_id"])',
             self.db_path,text],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=15,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        self.assertEqual(result.returncode,0,result.stderr)
        item_id=result.stdout.strip()
        status,after=self.request(query)
        self.assertEqual(status,200)
        self.assertNotIn(item_id,[row['item_id'] for row in before])
        self.assertEqual(after[0]['item_id'],item_id)
        self.assertEqual(after[0]['title'],text)
        _,stats=self.request('/api/stats')
        self.assertEqual(stats['cache']['last_invalidation'],'content_revision')
        self.assertEqual(stats['cache']['content_revision'],first_stats['cache']['content_revision']+1)
        self.assertEqual(stats['cache']['invalidations'],first_stats['cache']['invalidations']+1)
        self.assertEqual(self.request(query),(200,after))

    def test_concurrent_http_publish_read_and_block_preserve_state(self):
        query='/api/recommend?user_id=u0001&k=100'
        status,before=self.request(query)
        self.assertEqual(status,200)
        _,initial_stats=self.request('/api/stats')
        jobs=[('approved',i) for i in range(4)]+[('read',i) for i in range(4)]+[('blocked',i) for i in range(2)]
        start=Barrier(len(jobs),timeout=10)
        def request_job(job):
            kind,index=job
            # Each HTTP worker owns its opener and request; no shared client state.
            opener=build_opener(ProxyHandler({}))
            start.wait()
            if kind=='read':
                return kind,self.request(query,opener=opener)
            text='加微信购买代写服务' if kind=='blocked' else f'并发HTTP发布学习交流{index}'
            return kind,self.request('/api/publish',{'user_id':'u0100','text':text},opener=opener)
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futures=[pool.submit(request_job,job) for job in jobs]
            try:
                results=[future.result(timeout=15) for future in futures]
            finally:
                start.abort()
        approved,reads=[],[]
        for kind,(status,value) in results:
            self.assertEqual(status,200)
            if kind=='approved':
                self.assertTrue(value['published'])
                approved.append(value['item_id'])
            elif kind=='blocked':
                self.assertFalse(value['published'])
                self.assertIsNone(value['item_id'])
            else:
                reads.append(value)
        self.assertEqual(len(set(approved)),4)
        old_ids=[row['item_id'] for row in before]
        final=sorted(approved+old_ids,reverse=True)
        for rows in reads:
            ids=[row['item_id'] for row in rows]
            self.assertEqual(ids,final[-len(ids):] if ids else [])
        status,after=self.request(query)
        self.assertEqual(status,200)
        self.assertEqual([row['item_id'] for row in after],final)
        _,stats=self.request('/api/stats')
        self.assertEqual(stats['items'],initial_stats['items']+4)
        self.assertEqual(stats['cache']['content_revision'],initial_stats['cache']['content_revision']+4)
        self.assertEqual(stats['cache']['invalidations'],initial_stats['cache']['invalidations']+4)
        self.assertEqual(stats['cache_size'],stats['cache']['size'])

    def test_login(self):
        status, user = self.request("/api/login", {"user_id": "u0001"})
        self.assertEqual(status, 200)
        self.assertEqual(user["user_id"], "u0001")

    def test_unknown_login(self):
        status, _ = self.request("/api/login", {"user_id": "u9999"})
        self.assertEqual(status, 404)

    def test_login_rejects_invalid_types_missing_fields_and_extra_fields(self):
        examples = [
            {}, [], 'u0100', 100, True, b'null', b'{"user_id":',
            {'user_id': []}, {'user_id': {}}, {'user_id': None},
            {'user_id': 100}, {'user_id': False}, {'user_id': ''},
            {'user_id': '  '}, {'user_id': 'u' * 33},
            {'user_id': 'u0100', 'password': 'unsupported'},
        ]
        for body in examples:
            with self.subTest(body=body):
                status, error = self.request('/api/login', body)
                self.assertEqual(status, 422)
                self.assertIsInstance(error['detail'], list)
        status, error = self.request('/api/login', method='POST')
        self.assertEqual(status, 422)
        self.assertIsInstance(error['detail'], list)

    def test_login_strips_surrounding_whitespace(self):
        status, result = self.request('/api/login', {'user_id': '  u0100  '})
        self.assertEqual(status, 200)
        self.assertEqual(result, {'user_id': 'u0100', 'name': '用户0100'})

    def test_unknown_user_error_contract(self):
        for path, body in [
            ('/api/login', {'user_id': 'u9999'}),
            ('/api/publish', {'user_id': 'u9999', 'text': '图书馆一起自习'}),
            ('/api/recommend?user_id=u9999', None),
        ]:
            with self.subTest(path=path):
                status, error = self.request(path, body)
                self.assertEqual(status, 404)
                self.assertEqual(error, {'detail': 'user not found'})

    def test_recommendation_response(self):
        status, items = self.request("/api/recommend?user_id=u0100&k=10")
        self.assertEqual(status, 200)
        self.assertEqual(len(items), 10)
        self.assertEqual(len({item["item_id"] for item in items}), 10)
        with (ROOT/'data/interactions.csv').open(encoding='utf-8',newline='') as stream:
            seen = {row['item_id'] for row in csv.DictReader(stream) if row['user_id']=='u0100'}
        for item in items:
            self.assertTrue(item["reason"])
            self.assertIsInstance(item["score"], (int, float))
            evidence = item['evidence']
            self.assertEqual(item['score'],round(evidence['raw_score'],4))
            for source in evidence['sources']:
                self.assertIn(source['item_id'],seen)
                self.assertIn(source['item_id'],item['reason'])
                self.assertNotEqual(source['item_id'],item['item_id'])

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

    def test_recommendation_user_parameter_contract(self):
        for path in ('/api/recommend', '/api/recommend?user_id=',
                     '/api/recommend?user_id=' + 'u' * 33):
            with self.subTest(path=path):
                status, error = self.request(path)
                self.assertEqual(status, 422)
                self.assertIsInstance(error['detail'], list)

    def test_audit_limit_contract_rejects_zero_negative_and_unbounded_values(self):
        for value in ('0', '-1', '101', 'abc', '1.5', ''):
            with self.subTest(limit=value):
                status, error = self.request('/api/audit?limit=' + value)
                self.assertEqual(status, 422)
                self.assertIsInstance(error['detail'], list)
        for path in ('/api/audit', '/api/audit?limit=1', '/api/audit?limit=100'):
            with self.subTest(path=path):
                status, rows = self.request(path)
                self.assertEqual(status, 200)
                self.assertIsInstance(rows, list)
                self.assertLessEqual(len(rows), 100)

    def test_success_contracts_for_first_and_cached_recommendations(self):
        path = '/api/recommend?user_id=u0100&k=3'
        first, second = self.request(path), self.request(path)
        self.assertEqual(first, second)
        self.assertEqual(first[0], 200)
        for row in first[1]:
            self.assertEqual(set(row), {'item_id', 'title', 'category', 'score', 'reason','evidence'})
            self.assertIsInstance(row['score'], float)
        status, stats = self.request('/api/stats')
        self.assertEqual(status, 200)
        self.assertEqual(set(stats), {
            'users', 'items', 'interactions', 'llm_backend', 'llm_model', 'warm_sec', 'cache_size','cache'})
        self.assertEqual(stats['cache_size'],stats['cache']['size'])
        self.assertEqual(stats['cache']['policy'],'lru_fixed_ttl_v1')
        for key in ('users', 'items', 'interactions', 'cache_size'):
            self.assertIs(type(stats[key]), int)
            self.assertGreaterEqual(stats[key], 0)

    def test_publish_rejects_extra_fields_before_any_state_change(self):
        _, before = self.request('/api/stats')
        _, audits = self.request('/api/audit?limit=100')
        status, error = self.request('/api/publish', {
            'user_id': 'u0100', 'text': '图书馆一起自习', 'label': 'normal'})
        self.assertEqual(status, 422)
        self.assertIsInstance(error['detail'], list)
        _, after = self.request('/api/stats')
        self.assertEqual(after['items'], before['items'])
        self.assertEqual(self.request('/api/audit?limit=100')[1], audits)

    def test_publish_and_audit_success_fields_are_explicit(self):
        status, result = self.request('/api/publish', {
            'user_id': 'u0100', 'text': '资料免费领，加微信'})
        self.assertEqual(status, 200)
        self.assertEqual(set(result), {'audit', 'moderation','published', 'item_id'})
        self.assertEqual(set(result['audit']), {'label', 'confidence', 'evidence'})
        self.assertIs(result['published'], False)
        self.assertIsNone(result['item_id'])
        status, rows = self.request('/api/audit?limit=1')
        self.assertEqual(status, 200)
        self.assertEqual(set(rows[0]), {'text', 'label', 'confidence', 'evidence','moderation'})
        self.assertEqual(rows[0]['moderation']['source'],'mock')
        self.assertEqual(rows[0]['moderation']['attempts'],1)

    def test_openapi_documents_requests_responses_and_error_statuses(self):
        status, schema = self.request('/openapi.json')
        self.assertEqual(status, 200)
        self.assertEqual(schema['info']['version'], '0.5.1')
        self.assertIn('cache',schema['components']['schemas']['StatsResponse']['required'])
        self.assertIn('content_revision',schema['components']['schemas']['CacheStats']['required'])
        self.assertEqual(schema['components']['schemas']['CacheStats']['properties']['policy']['const'],'lru_fixed_ttl_v1')
        self.assertIn('moderation',schema['components']['schemas']['PublishResponse']['required'])
        self.assertIn('evidence',schema['components']['schemas']['Recommendation']['required'])
        self.assertIn('503',schema['paths']['/api/recommend']['get']['responses'])
        components = schema['components']['schemas']
        self.assertFalse(components['LoginBody']['additionalProperties'])
        self.assertFalse(components['PublishBody']['additionalProperties'])
        self.assertEqual(set(components['PublishBody']['required']), {'user_id', 'text'})
        response_names = {'login': 'LoginResponse', 'publish': 'PublishResponse',
                          'recommend': 'Recommendation', 'audit': 'AuditRecord', 'stats': 'StatsResponse'}
        for name, model in response_names.items():
            with self.subTest(api=name):
                method = 'post' if name in ('login', 'publish') else 'get'
                responses = schema['paths']['/api/' + name][method]['responses']
                success = responses['200']['content']['application/json']['schema']
                if name in ('recommend', 'audit'):
                    self.assertEqual(success['type'], 'array')
                    success = success['items']
                self.assertEqual(success['$ref'], '#/components/schemas/' + model)
                if name != 'stats':
                    self.assertIn('422', responses)
                if name in ('login', 'publish', 'recommend'):
                    self.assertIn('404', responses)
                if name == 'publish':
                    self.assertIn('502', responses)
                    self.assertIn('503', responses)
        for endpoint, parameter in (('audit', 'limit'), ('recommend', 'k')):
            operation = schema['paths']['/api/' + endpoint]['get']
            spec = next(item['schema'] for item in operation['parameters'] if item['name'] == parameter)
            self.assertEqual((spec['minimum'], spec['maximum']), (1, 100))
        status, html = self.request('/docs')
        self.assertEqual(status, 200)
        self.assertIn('/openapi.json', html)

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
        self.assertIn("尚无模型交互特征", post["reason"])
        self.assertEqual(post["score"], 0.0)
        self.assertEqual(post['evidence']['status'],'new_content')
        self.assertEqual(post['evidence']['sources'],[])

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
        self.assertEqual(self.request('/api/recommend?user_id=u0001&k=100')[0],200)
        _, before = self.request("/api/stats")
        self.stop_server()
        self.start_server()
        _, after = self.request("/api/stats")
        self.assertEqual(after["items"], before["items"])
        self.assertIsNone(after['cache']['content_revision'])
        self.assertEqual(after['cache']['size'],0)
        _, items = self.request("/api/recommend?user_id=u0001&k=100")
        self.assertIn(result["item_id"], {item["item_id"] for item in items})
        _, rebound = self.request('/api/stats')
        self.assertEqual(rebound['cache']['content_revision'],before['cache']['content_revision'])
        _, next_result = self.request("/api/publish", {"user_id": "u0100", "text": text})
        self.assertNotEqual(next_result["item_id"], result["item_id"])


if __name__ == "__main__":
    unittest.main()
