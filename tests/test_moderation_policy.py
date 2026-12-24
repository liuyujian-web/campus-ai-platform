"""Deterministic retry/fallback protocol, provenance and publication isolation."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from importlib import import_module
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from pydantic import ValidationError

from app.schemas import ModerationExecution, PublishBody, PublishResponse
from app.recommendation_cache import RecommendationCache
from ml.llm_client import LLMClient
from ml.moderation_contract import ModerationContractError, ModerationUnavailableError
from ml.moderation_policy import ModerationPolicy, ModerationExecutionError, run_moderation, validate_execution


def completion(label='normal'):
    return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps({
        'label':label,'confidence':.62,'evidence':'' if label=='normal' else '手机号'})}}]}


def client_with(*effects,backend='local'):
    client = Mock(backend=backend)
    client.moderate.side_effect = effects
    return client


NORMAL = {'label':'normal','confidence':.62,'evidence':''}


class RetryTests(unittest.TestCase):
    def test_second_attempt_success_keeps_safe_trace_and_timeout(self):
        client = client_with(ModerationUnavailableError('backend_unavailable'),NORMAL)
        with patch('ml.moderation_policy.time.sleep') as sleep:
            out = run_moderation(client,'原文文本',ModerationPolicy(timeout=4,backoff=.2))
        e = out['moderation']
        self.assertEqual(out['audit'],NORMAL)
        self.assertEqual((e['source'],e['status'],e['attempts']),('remote','complete',2))
        self.assertEqual(e['failures'],[{'attempt':1,'kind':'unavailable','code':'backend_unavailable','retryable':True}])
        self.assertEqual(e['retry_delays'],[.2])
        sleep.assert_called_once_with(.2)
        self.assertEqual(client.moderate.call_args_list[0].kwargs,{'timeout':4})
        self.assertEqual(client.moderate.call_count,2)
        ModerationExecution(**e)

    def test_parse_retry_keeps_original_input_and_never_replays_model_text(self):
        client = LLMClient(backend='local')
        invalid = {'choices':[{'finish_reason':'stop','message':{'content':'private raw output'}}]}
        with patch('ml.llm_client._post_json',side_effect=[invalid,completion()]) as post:
            out = run_moderation(client,'原文不得被替换',ModerationPolicy(backoff=0))
        self.assertEqual(out['moderation']['attempts'],2)
        for call in post.call_args_list:
            self.assertEqual(call.args[1]['messages'][-1],{'role':'user','content':'原文不得被替换'})
            self.assertNotIn('private raw output',json.dumps(call.args[1]))
        self.assertNotIn('private',json.dumps(out))

    def test_exhaustion_has_exact_limit_exponential_delays_and_no_default_mock(self):
        for count in (1,2,3):
            client = client_with(*[ModerationContractError('invalid_json') for _ in range(count)])
            with self.subTest(count=count),patch('ml.moderation_policy.time.sleep') as sleep, \
                    patch.object(LLMClient,'_mock') as mock,self.assertRaises(ModerationExecutionError) as error:
                run_moderation(client,'测试原文',ModerationPolicy(max_attempts=count,backoff=.25))
            self.assertEqual(client.moderate.call_count,count)
            self.assertEqual([c.args[0] for c in sleep.call_args_list],[.25,.5][:count-1])
            self.assertEqual(error.exception.status_code,502)
            self.assertEqual(error.exception.execution['source'],'none')
            self.assertEqual(len(error.exception.execution['failures']),count)
            mock.assert_not_called()

    def test_backoff_is_capped_and_last_failure_does_not_sleep(self):
        client = client_with(ModerationUnavailableError('backend_unavailable'),
                             ModerationUnavailableError('backend_unavailable'),NORMAL)
        with patch('ml.moderation_policy.time.sleep') as sleep:
            out = run_moderation(client,'原始文本',ModerationPolicy(backoff=2))
        self.assertEqual([c.args[0] for c in sleep.call_args_list],[2.,2.])
        self.assertEqual(out['moderation']['retry_delays'],[2.,2.])

    def test_http_retryability_and_refusal_never_fallback(self):
        for status,retry in ((400,False),(401,False),(403,False),(404,False),(408,True),(429,True),(500,True),(503,True)):
            client = LLMClient(backend='local')
            with self.subTest(status=status),patch('ml.llm_client._post_json',
                    side_effect=HTTPError('private-url',status,'private-key',{},None)) as post, \
                    patch.object(client,'_mock') as mock,self.assertRaises(ModerationExecutionError) as error:
                run_moderation(client,'原始文本',ModerationPolicy(backoff=0))
            self.assertEqual(post.call_count,3 if retry else 1)
            self.assertEqual(error.exception.status_code,503)
            self.assertEqual(error.exception.execution['failures'][-1]['retryable'],retry)
            self.assertNotIn('private',json.dumps(error.exception.execution))
            mock.assert_not_called()
        for refusal in ({'finish_reason':'content_filter','message':{'content':''}},
                        {'finish_reason':'stop','message':{'content':'','refusal':'no'}}):
            with patch('ml.llm_client._post_json',return_value={'choices':[refusal]}) as post, \
                    patch.object(LLMClient,'_mock') as mock,self.assertRaises(ModerationExecutionError):
                run_moderation(LLMClient(backend='local'),'原始文本',ModerationPolicy(fallback='mock',backoff=0))
            post.assert_called_once()
            mock.assert_not_called()

    def test_truncated_result_retried_but_valid_blocked_label_not_retried(self):
        truncated = completion()
        truncated['choices'][0]['finish_reason']='length'
        with patch('ml.llm_client._post_json',side_effect=[truncated,completion('privacy')]) as post:
            out = run_moderation(LLMClient(backend='local'),'原文手机号',ModerationPolicy(backoff=0))
        self.assertEqual(post.call_count,2)
        self.assertEqual(out['audit']['label'],'privacy')
        self.assertEqual(out['moderation']['source'],'remote')

    def test_mixed_failure_uses_last_kind_and_safe_reason_codes(self):
        client = client_with(ModerationContractError('private-text'),ModerationUnavailableError('private-url'))
        with self.assertRaises(ModerationExecutionError) as error:
            run_moderation(client,'原始文本',ModerationPolicy(max_attempts=2,backoff=0))
        self.assertEqual(error.exception.status_code,503)
        self.assertEqual([f['code'] for f in error.exception.execution['failures']],['invalid_output','backend_unavailable'])
        self.assertNotIn('private',str(error.exception))

    def test_input_unknown_backend_and_bad_policy_fail_before_requests(self):
        client = Mock(backend='local')
        for text in ('',' \n',None,True,'字'*2001):
            with self.subTest(text_type=type(text).__name__),self.assertRaises(ModerationContractError):
                run_moderation(client,text)
        client.moderate.assert_not_called()
        with self.assertRaises(ModerationUnavailableError):
            run_moderation(Mock(backend='typo'),'原始文本')
        with self.assertRaises(ValueError):
            run_moderation(client,'原始文本',{})

    def test_explicit_mock_is_single_attempt_and_trace_is_not_remote(self):
        with patch('ml.llm_client._post_json',side_effect=AssertionError('No remote')):
            out = run_moderation(LLMClient(backend='mock'),'图书馆一起自习')
        self.assertEqual(out['moderation']['source'],'mock')
        self.assertEqual(out['moderation']['attempts'],1)
        self.assertEqual(out['moderation']['failures'],[])
        ModerationExecution(**out['moderation'])

    def test_explicit_fallback_records_all_failures_and_is_review_only(self):
        for label_text in ('图书馆一起自习','原文手机号'):
            client = client_with(*[ModerationUnavailableError('backend_unavailable') for _ in range(3)])
            out = run_moderation(client,label_text,ModerationPolicy(fallback='mock',backoff=0))
            e = out['moderation']
            self.assertEqual((e['source'],e['status'],e['fallback_attempts']),('fallback_mock','review_required',1))
            self.assertEqual(e['attempts'],3)
            self.assertEqual(len(e['failures']),3)
            self.assertIn(out['audit']['label'],('normal','privacy'))
            ModerationExecution(**e)
            row = {**out,'published':False,'item_id':None}
            PublishResponse(**row)
            with self.assertRaises(ValidationError):
                PublishResponse(**{**row,'published':True,'item_id':'p00000001'})

    def test_auth_failure_cannot_switch_to_mock_even_when_enabled(self):
        with patch('ml.llm_client._post_json',side_effect=HTTPError('url',401,'reason',{},None)) as post, \
                patch.object(LLMClient,'_mock') as mock,self.assertRaises(ModerationExecutionError):
            run_moderation(LLMClient(backend='local'),'原始文本',ModerationPolicy(fallback='mock',backoff=0))
        post.assert_called_once()
        mock.assert_not_called()
        # A replacement client's contradictory flag must not override terminal codes.
        client = client_with(ModerationUnavailableError('model_refused',retryable=True))
        with self.assertRaises(ModerationExecutionError):
            run_moderation(client,'原文文本',ModerationPolicy(fallback='mock',backoff=0))
        client.moderate.assert_called_once()

    def test_broken_offline_fallback_has_no_decision_and_records_local_attempt(self):
        client = client_with(ModerationUnavailableError('backend_unavailable'))
        with patch.object(LLMClient,'moderate',side_effect=ModerationContractError('invalid_output')), \
                self.assertRaises(ModerationExecutionError) as error:
            run_moderation(client,'原始文本',ModerationPolicy(max_attempts=1,fallback='mock',backoff=0))
        self.assertEqual(error.exception.status_code,502)
        self.assertEqual(error.exception.execution['source'],'none')
        self.assertEqual(error.exception.execution['fallback_attempts'],1)

    def test_concurrent_calls_do_not_share_trace_or_wait_state(self):
        def one(index):
            effects = [ModerationContractError('invalid_json')]*index+[NORMAL]
            return run_moderation(client_with(*effects),f'原文{index}',ModerationPolicy(backoff=0))
        with ThreadPoolExecutor(max_workers=3) as pool:
            outputs = list(pool.map(one,range(3)))
        self.assertEqual([o['moderation']['attempts'] for o in outputs],[1,2,3])
        outputs[2]['moderation']['failures'][0]['code']='changed'
        self.assertEqual(outputs[1]['moderation']['failures'][0]['code'],'invalid_json')


class ConfigurationTests(unittest.TestCase):
    def test_environment_is_bounded_and_invalid_values_are_not_echoed(self):
        with patch.dict(os.environ,{'LLM_MODERATION_MAX_ATTEMPTS':'2','LLM_MODERATION_TIMEOUT':'4',
                                    'LLM_MODERATION_BACKOFF':'0','LLM_MODERATION_FALLBACK':'mock'}):
            self.assertEqual(ModerationPolicy.from_env(),ModerationPolicy(2,4.,0.,'mock'))
        for key,value in (('LLM_MODERATION_MAX_ATTEMPTS','4'),('LLM_MODERATION_MAX_ATTEMPTS','0'),
                          ('LLM_MODERATION_TIMEOUT','nan'),('LLM_MODERATION_TIMEOUT','31'),
                          ('LLM_MODERATION_BACKOFF','-1'),('LLM_MODERATION_BACKOFF','3'),
                          ('LLM_MODERATION_FALLBACK','private-key')):
            with self.subTest(key=key,value=value),patch.dict(os.environ,{key:value}),self.assertRaises(ValueError) as error:
                ModerationPolicy.from_env()
            self.assertNotIn(value,str(error.exception))

    def test_constructor_rejects_booleans_nonfinite_and_bad_ranges(self):
        for kwargs in ({'max_attempts':True},{'max_attempts':1.},{'timeout':True},{'timeout':0},
                       {'timeout':float('inf')},{'backoff':float('nan')},{'fallback':[]},{'fallback':True}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                ModerationPolicy(**kwargs)

    def test_trace_validation_rejects_inconsistent_or_injected_metadata(self):
        out = run_moderation(client_with(ModerationContractError('invalid_json'),NORMAL),'原文文本',ModerationPolicy(backoff=0))
        valid = out['moderation']
        validate_execution(valid)
        for key,value in (('attempts',True),('attempts',3),('source','fallback_mock'),('status','review_required'),
                          ('backend','mock'),('failures',[]),('retry_delays',[]),('fallback_attempts',1)):
            with self.subTest(key=key),self.assertRaises(ValueError):
                validate_execution({**valid,key:value})
        changed = deepcopy(valid)
        changed['failures'][0]['code']='private raw output'
        with self.assertRaises(ValidationError):
            ModerationExecution(**changed)


class PublishPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.runtime.cleanup)
        with patch.dict(os.environ,{'CAMPUS_DB_PATH':str(Path(cls.runtime.name)/'policy.sqlite3'),'LLM_BACKEND':'mock'}):
            cls.api = import_module('app.main')

    def test_success_after_retry_persists_once_and_saves_matching_provenance(self):
        client = client_with(ModerationContractError('invalid_json'),NORMAL)
        store = Mock()
        store.add.return_value={'item_id':'p00000001'}
        cache = RecommendationCache()
        cache['keep']=[1]
        state = {'llm':client,'cache':cache,'audit':[],'moderation_policy':ModerationPolicy(backoff=0)}
        with patch.dict(self.api.ENGINE,state),patch.object(self.api,'STORE',store):
            out = self.api.publish(PublishBody(user_id='u0100',text='图书馆一起自习'))
        self.assertTrue(out['published'])
        store.add.assert_called_once()
        self.assertEqual(state['cache'],{})
        self.assertEqual(len(state['audit']),1)
        self.assertEqual(state['audit'][0]['moderation'],out['moderation'])
        self.assertEqual(out['moderation']['attempts'],2)

    def test_degraded_normal_is_not_published_and_does_not_clear_cache(self):
        client = client_with(*[ModerationUnavailableError('backend_unavailable')]*3)
        store = Mock()
        state = {'llm':client,'cache':{'keep':1},'audit':[],
                 'moderation_policy':ModerationPolicy(fallback='mock',backoff=0)}
        with patch.dict(self.api.ENGINE,state),patch.object(self.api,'STORE',store):
            out = self.api.publish(PublishBody(user_id='u0100',text='图书馆一起自习'))
        self.assertEqual(out['audit']['label'],'normal')
        self.assertFalse(out['published'])
        self.assertIsNone(out['item_id'])
        self.assertEqual(state['cache'],{'keep':1})
        self.assertEqual(state['audit'][0]['moderation']['status'],'review_required')
        store.add.assert_not_called()
        PublishResponse(**out)

    def test_exhaustion_returns_count_headers_without_state_mutations(self):
        client = client_with(*[ModerationUnavailableError('backend_unavailable')]*3)
        store = Mock()
        state = {'llm':client,'cache':{'keep':1},'audit':[],'moderation_policy':ModerationPolicy(backoff=0)}
        with patch.dict(self.api.ENGINE,state),patch.object(self.api,'STORE',store),self.assertRaises(self.api.HTTPException) as error:
            self.api.publish(PublishBody(user_id='u0100',text='图书馆一起自习'))
        self.assertEqual(error.exception.status_code,503)
        self.assertEqual(error.exception.headers,{'X-Moderation-Attempts':'3','X-Moderation-Retries':'2',
                                                 'X-Moderation-Fallback-Attempts':'0'})
        self.assertEqual(state['cache'],{'keep':1})
        self.assertEqual(state['audit'],[])
        store.add.assert_not_called()


if __name__=='__main__':
    unittest.main()
