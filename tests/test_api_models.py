"""Boundary regression cases for the HTTP contract and pre-publication validation."""
import asyncio
from importlib import import_module
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from pydantic import ValidationError
from fastapi.exceptions import ResponseValidationError

from app.schemas import AuditResult, LoginBody, PublishBody, PublishResponse, Recommendation
from ml.recommendation_explanations import new_content_explanation
from ml.moderation_policy import ModerationPolicy
from ml.moderation_contract import ModerationUnavailableError


def mock_execution():
    return {'protocol':'bounded_moderation_attempts_explicit_fallback_v1','source':'mock','status':'complete',
            'backend':'mock','attempts':1,'max_attempts':3,'fallback_attempts':0,'fallback_policy':'error',
            'failures':[],'retry_delays':[]}


class ApiModelTests(unittest.TestCase):
    def test_user_ids_require_actual_strings(self):
        for value in ([], {}, 100, True, None):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    LoginBody(user_id=value)

    def test_publish_length_is_checked_after_trimming(self):
        valid = PublishBody(user_id=' u0100 ', text='  一起自习  ')
        self.assertEqual(valid.user_id, 'u0100')
        self.assertEqual(valid.text, '一起自习')
        self.assertEqual(valid.category, '社群动态')
        self.assertEqual(len(PublishBody(user_id='u0100', text='字' * 2000).text), 2000)
        for value in ('   ', '三字短', '字' * 2001, None, 1234, []):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    PublishBody(user_id='u0100', text=value)

    def test_moderation_confidence_is_finite_and_in_range(self):
        for value in (-0.01, 1.01, float('nan'), float('inf'), '0.5', True):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    AuditResult(label='normal', confidence=value, evidence='')
        for value in (0.0, 0.5, 1.0):
            self.assertEqual(AuditResult(label='normal', confidence=value, evidence='').confidence, value)

    def test_publish_response_enforces_item_and_moderation_consistency(self):
        for label, published, item_id in [
            ('normal', False, None), ('normal', True, None),
            ('ad', True, 'p00000001'), ('ad', False, 'p00000001'),
            ('normal', True, 'i0001'),
        ]:
            with self.subTest(label=label, published=published, item_id=item_id):
                with self.assertRaises(ValidationError):
                    PublishResponse(audit={'label': label, 'confidence': 0.5, 'evidence': ''},
                                    moderation=mock_execution(),published=published, item_id=item_id)
        for label, published, item_id in [('normal', True, 'p00000001'), ('privacy', False, None)]:
            result = PublishResponse(audit={'label': label, 'confidence': 0.5,
                                           'evidence': '' if label=='normal' else '手机号'},
                                     moderation=mock_execution(),published=published, item_id=item_id)
            self.assertEqual(result.item_id, item_id)

    def test_response_rejects_extra_fields_and_nonfinite_recommendation_scores(self):
        with self.assertRaises(ValidationError):
            AuditResult(label='normal', confidence=0.5, evidence='', hidden='unsupported')
        valid = dict(item_id='p00000001', title='资料', category='课程资料',score=0.,**new_content_explanation(0))
        Recommendation(**valid)
        for score in (float('nan'), float('inf'), '0.5'):
            with self.subTest(score=score):
                with self.assertRaises(ValidationError):
                    Recommendation(**{**valid,'score':score})


class ApiModerationBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.runtime.cleanup)
        with patch.dict(os.environ, {'CAMPUS_DB_PATH': str(Path(cls.runtime.name) / 'api.sqlite3'),
                                     'LLM_BACKEND': 'mock'}):
            cls.api = import_module('app.main')

    def asgi_request(self, path, method='GET', body=None, query=b''):
        """Exercise the real ASGI response boundary without adding an HTTP client dependency."""
        async def request():
            messages = []

            async def receive():
                return {'type': 'http.request', 'body': b'' if body is None else json.dumps(body).encode(),
                        'more_body': False}

            async def send(message):
                messages.append(message)

            await self.api.app({
                'type': 'http', 'asgi': {'version': '3.0'}, 'http_version': '1.1',
                'method': method, 'scheme': 'http', 'path': path, 'root_path': '',
                'query_string': query, 'headers': [(b'content-type', b'application/json')],
                'server': ('testserver', 80), 'client': ('127.0.0.1', 12345),
            }, receive, send)
            status = next(message['status'] for message in messages if message['type'] == 'http.response.start')
            payload = b''.join(message.get('body', b'') for message in messages
                               if message['type'] == 'http.response.body')
            return status, json.loads(payload)

        return asyncio.run(request())

    def test_cached_recommendations_are_validated_by_real_response_boundary(self):
        self.api.ENGINE['cache'].synchronize_content_version(self.api.STORE.content_version())
        row = {'item_id': 'p00000001', 'title': '测试资料', 'category': '课程资料',
               'score': 0., **new_content_explanation(0)}
        with patch.dict(self.api.ENGINE['cache'], {'u0100:3': [row]}, clear=True):
            status, result = self.asgi_request('/api/recommend', query=b'user_id=u0100&k=3')
            self.assertEqual((status, result), (200, [row]))
            row['score'] = 'invalid'
            self.api.ENGINE['cache']['u0100:3']=[row]
            # A direct JSONResponse used to bypass validation on a cache hit.
            with self.assertRaises(ResponseValidationError):
                self.asgi_request('/api/recommend', query=b'user_id=u0100&k=3')
            row['score'] = 0.
            row['evidence']['status'] = 'supported'
            self.api.ENGINE['cache']['u0100:3']=[row]
            with self.assertRaises(ResponseValidationError):
                self.asgi_request('/api/recommend', query=b'user_id=u0100&k=3')

    def test_invalid_moderation_has_documented_http_error_body(self):
        backend = Mock(backend='mock')
        backend.moderate.return_value = {'label': 'normal', 'confidence': 'invalid', 'evidence': ''}
        before = self.api.STORE.count()
        with patch.dict(self.api.ENGINE, {'llm': backend}):
            status, body = self.asgi_request('/api/publish', method='POST',
                                            body={'user_id': 'u0100', 'text': '图书馆一起自习'})
        self.assertEqual(status, 502)
        self.assertEqual(body, {'detail': 'invalid moderation response'})
        self.assertEqual(self.api.STORE.count(), before)

    def test_real_client_contract_and_unavailable_errors_cross_http_without_side_effects(self):
        backend = self.api.llm_client.LLMClient(backend='local')
        cases = [('not JSON','stop',502,'invalid moderation response'),
                 ('{"label":"normal","confidence":1,"evidence":""}','length',503,'moderation unavailable')]
        before = self.api.STORE.count()
        for content,finish,status,detail in cases:
            envelope = {'choices':[{'finish_reason':finish,'message':{'content':content}}]}
            cache,audits = {'keep':[1]},[]
            with self.subTest(status=status),patch.dict(self.api.ENGINE,{'llm':backend,'cache':cache,'audit':audits}), \
                    patch.object(self.api.llm_client,'_post_json',return_value=envelope):
                actual,body = self.asgi_request('/api/publish',method='POST',
                                                body={'user_id':'u0100','text':'图书馆一起自习'})
            self.assertEqual((actual,body),(status,{'detail':detail}))
            self.assertEqual(self.api.STORE.count(),before)
            self.assertEqual(cache,{'keep':[1]})
            self.assertEqual(audits,[])

    def test_http_degraded_normal_is_review_only_and_trace_is_validated(self):
        backend = self.api.llm_client.LLMClient(backend='local')
        before = self.api.STORE.count()
        cache,audits = {'keep':[1]},[]
        engine = {'llm':backend,'cache':cache,'audit':audits,
                  'moderation_policy':ModerationPolicy(max_attempts=2,backoff=0,fallback='mock')}
        with patch.dict(self.api.ENGINE,engine), \
                patch.object(self.api.llm_client,'_post_json',side_effect=TimeoutError()):
            status,body = self.asgi_request('/api/publish',method='POST',body={'user_id':'u0100','text':'图书馆一起自习'})
            audit_status,records = self.asgi_request('/api/audit')
        self.assertEqual((status,audit_status),(200,200))
        self.assertEqual(body['audit']['label'],'normal')
        self.assertFalse(body['published'])
        self.assertIsNone(body['item_id'])
        self.assertEqual(body['moderation']['source'],'fallback_mock')
        self.assertEqual(body['moderation']['status'],'review_required')
        self.assertEqual(body['moderation']['attempts'],2)
        self.assertEqual(records[0]['moderation'],body['moderation'])
        self.assertEqual(self.api.STORE.count(),before)
        self.assertEqual(cache,{'keep':[1]})

    def test_invalid_moderation_result_is_rejected_before_publication_or_cache_change(self):
        before = self.api.STORE.count()
        audits = list(self.api.ENGINE['audit'])
        original_cache = dict(self.api.ENGINE['cache'])
        invalid = [
            {}, None, [], {'label': 'unknown', 'confidence': 0.5, 'evidence': ''},
            {'label': 'normal', 'confidence': 2.0, 'evidence': ''},
            {'label': 'normal', 'confidence': float('nan'), 'evidence': ''},
            {'label': 'normal', 'confidence': 0.5},  # Missing evidence must not imply approval.
        ]
        try:
            for value in invalid:
                with self.subTest(value=value):
                    self.api.ENGINE['cache']['boundary-test'] = []
                    backend = Mock(backend='mock')
                    backend.moderate.return_value = value
                    with patch.dict(self.api.ENGINE, {'llm': backend}):
                        with self.assertRaises(self.api.HTTPException) as result:
                            self.api.publish(PublishBody(user_id='u0100', text='图书馆一起自习'))
                    self.assertEqual(result.exception.status_code, 502)
                    self.assertEqual(result.exception.detail, 'invalid moderation response')
                    self.assertEqual(self.api.STORE.count(), before)
                    self.assertEqual(self.api.ENGINE['audit'], audits)
                    self.assertIn('boundary-test', self.api.ENGINE['cache'])
        finally:
            self.api.ENGINE['cache'].clear()
            self.api.ENGINE['cache'].update(original_cache)

    def test_absent_quote_returns_502_without_database_audit_or_cache_changes(self):
        for backend in (Mock(backend='local'),self.api.llm_client.LLMClient(backend='local')):
            value = {'label':'privacy','confidence':.9,'evidence':'private-fabricated-quote'}
            if isinstance(backend,Mock):
                backend.moderate.return_value=value
            cache,audits = {'keep':[1]},[]
            before = self.api.STORE.count()
            engine = {'llm':backend,'cache':cache,'audit':audits,
                      'moderation_policy':ModerationPolicy(backoff=0)}
            envelope = {'choices':[{'finish_reason':'stop','message':{'content':json.dumps(value)}}]}
            with self.subTest(backend=type(backend).__name__),patch.dict(self.api.ENGINE,engine), \
                    patch.object(self.api.llm_client,'_post_json',return_value=envelope):
                status,body = self.asgi_request('/api/publish',method='POST',
                    body={'user_id':'u0100','text':'原始文本不含引用'})
            self.assertEqual((status,body),(502,{'detail':'invalid moderation response'}))
            self.assertEqual(self.api.STORE.count(),before)
            self.assertEqual(cache,{'keep':[1]})
            self.assertEqual(audits,[])

    def test_invalid_backend_and_oversize_transport_return_503_without_state_changes(self):
        for invalid_config in (True,False):
            backend = self.api.llm_client.LLMClient(backend='local',
                base_url='file:///private-key' if invalid_config else 'http://test.invalid/v1')
            cache,audits = {'keep':[1]},[]
            before = self.api.STORE.count()
            engine = {'llm':backend,'cache':cache,'audit':audits,
                      'moderation_policy':ModerationPolicy(backoff=0,fallback='mock')}
            with self.subTest(config=invalid_config),patch.dict(self.api.ENGINE,engine), \
                    patch.object(self.api.llm_client,'_post_json',
                        side_effect=ModerationUnavailableError('response_too_large',retryable=False)) as post:
                status,body = self.asgi_request('/api/publish',method='POST',
                    body={'user_id':'u0100','text':'合成测试用例'})
            self.assertEqual((status,body),(503,{'detail':'moderation unavailable'}))
            self.assertEqual(post.call_count,0 if invalid_config else 1)
            self.assertEqual(cache,{'keep':[1]})
            self.assertEqual(audits,[])
            self.assertEqual(self.api.STORE.count(),before)

    def test_publish_boundary_rechecks_source_even_if_orchestration_is_replaced(self):
        value = {'label':'privacy','confidence':.9,'evidence':'缺失引用'}
        cache,audits = {'keep':[1]},[]
        before = self.api.STORE.count()
        with patch.dict(self.api.ENGINE,{'cache':cache,'audit':audits}), \
                patch.object(self.api,'run_moderation',return_value={'audit':value,'moderation':mock_execution()}):
            status,body = self.asgi_request('/api/publish',method='POST',
                body={'user_id':'u0100','text':'原始文本'})
        self.assertEqual((status,body),(502,{'detail':'invalid moderation response'}))
        self.assertEqual(self.api.STORE.count(),before)
        self.assertEqual(cache,{'keep':[1]})
        self.assertEqual(audits,[])

    def test_late_quote_roundtrips_to_audit_and_tampered_source_is_rejected(self):
        text = '中性前文'*30+'手机号'
        cache,audits = {'keep':[1]},[]
        engine = {'llm':self.api.llm_client.LLMClient(backend='mock'),'cache':cache,'audit':audits}
        before = self.api.STORE.count()
        with patch.dict(self.api.ENGINE,engine):
            status,body = self.asgi_request('/api/publish',method='POST',body={'user_id':'u0100','text':text})
            audit_status,rows = self.asgi_request('/api/audit')
            self.assertEqual((status,audit_status),(200,200))
            self.assertEqual(body['audit']['evidence'],'手机号')
            self.assertEqual(rows[0]['text'],text)
            self.assertEqual(rows[0]['evidence'],body['audit']['evidence'])
            self.assertFalse(body['published'])
            audits[0]['text']='篡改后的原文'
            with self.assertRaises(ResponseValidationError):
                self.asgi_request('/api/audit')
        self.assertEqual(self.api.STORE.count(),before)
        self.assertEqual(cache,{'keep':[1]})


if __name__ == '__main__':
    unittest.main()
