"""Deterministic cache boundaries and application integration, without timing sleeps."""
from importlib import import_module
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock, patch

from pydantic import ValidationError

from app.recommendation_cache import RecommendationCache
from app.schemas import CacheStats, StatsResponse, PublishBody
from ml.llm_client import LLMClient
from ml.moderation_policy import ModerationPolicy


class Clock:
    def __init__(self):
        self.now=0.

    def __call__(self):
        return self.now


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.clock=Clock()
        self.cache=RecommendationCache(2,10,clock=self.clock)

    def test_hit_miss_empty_values_and_detached_nested_input_and_output(self):
        self.assertIsNone(self.cache.get('missing'))
        value=[{'evidence':{'sources':[{'item_id':'i0001'}]}}]
        self.cache['user:3']=value
        value[0]['evidence']['sources'][0]['item_id']='changed-input'
        first=self.cache['user:3']
        first[0]['evidence']['sources'][0]['item_id']='changed-output'
        self.assertEqual(self.cache['user:3'][0]['evidence']['sources'][0]['item_id'],'i0001')
        self.cache['empty']=[]
        self.assertEqual(self.cache.get('empty'),[])
        stats=self.cache.snapshot()
        self.assertEqual((stats['hits'],stats['misses'],stats['sets']),(3,1,2))

    def test_fixed_ttl_boundary_does_not_extend_on_a_hit(self):
        self.cache['a']=[1]
        self.clock.now=9.999
        self.assertEqual(self.cache['a'],[1])
        self.clock.now=10.
        self.assertIsNone(self.cache.get('a'))
        stats=self.cache.snapshot()
        self.assertEqual((stats['hits'],stats['misses'],stats['expirations'],stats['size']),(1,1,1,0))
        self.assertEqual(stats['evictions'],0)

    def test_lru_order_and_replacement_not_fifo_or_duplicate_entry(self):
        self.cache['a']=[1]
        self.cache['b']=[2]
        self.assertEqual(self.cache['a'],[1])
        self.cache['c']=[3]
        self.assertNotIn('b',self.cache)
        self.assertEqual(list(self.cache),['a','c'])
        self.clock.now=5
        self.cache['a']=[4]
        self.assertEqual(list(self.cache),['c','a'])
        self.assertEqual(self.cache.snapshot()['evictions'],1)
        self.clock.now=10
        self.assertEqual(self.cache['a'],[4])
        self.assertNotIn('c',self.cache)

    def test_expired_entries_are_removed_before_capacity_eviction_even_if_recently_used(self):
        self.cache['a']=[1]
        self.clock.now=2
        self.cache['b']=[2]
        self.cache['a']
        self.clock.now=10
        self.cache['c']=[3]
        self.assertEqual(list(self.cache),['b','c'])
        self.assertEqual(self.cache.snapshot()['expirations'],1)
        self.assertEqual(self.cache.snapshot()['evictions'],0)

    def test_snapshot_len_membership_iteration_do_not_count_hits_or_refresh_ttl(self):
        self.cache['a']=[1]
        self.assertIn('a',self.cache)
        self.assertEqual(list(self.cache),['a'])
        self.assertEqual(len(self.cache),1)
        stats=self.cache.snapshot()
        stats['hits']=999
        self.assertEqual(self.cache.snapshot()['hits'],0)
        self.clock.now=10
        self.assertEqual(self.cache.snapshot()['size'],0)
        self.assertEqual(self.cache.snapshot()['expirations'],1)

    def test_invalidation_counts_events_entries_generation_and_empty_cache(self):
        self.cache['a']=[1]
        self.cache['b']=[2]
        self.cache.invalidate('publication')
        self.cache.invalidate('model_refresh')
        stats=self.cache.snapshot()
        self.assertEqual((stats['invalidations'],stats['invalidated_entries'],stats['generation']),(2,2,2))
        self.assertEqual(stats['last_invalidation'],'model_refresh')
        self.assertEqual(stats['sets'],2)
        self.cache.clear()
        self.assertEqual(self.cache.snapshot()['last_invalidation'],'manual')
        self.assertEqual(self.cache.snapshot()['generation'],3)
        self.assertEqual(self.cache.snapshot()['invalidated_entries'],2)

    def test_expired_entries_not_double_counted_as_invalidated(self):
        self.cache['a']=[1]
        self.clock.now=10
        self.cache.invalidate('publication')
        stats=self.cache.snapshot()
        self.assertEqual((stats['expirations'],stats['invalidated_entries']),(1,0))

    def test_invalid_configuration_and_environment_values_fail_without_echo(self):
        for kwargs in ({'max_entries':0},{'max_entries':4097},{'max_entries':True},{'max_entries':1.},
                       {'ttl_seconds':0},{'ttl_seconds':3601},{'ttl_seconds':True},
                       {'ttl_seconds':float('nan')},{'ttl_seconds':float('inf')}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                RecommendationCache(**kwargs)
        with patch.dict(os.environ,{'RECOMMEND_CACHE_MAX_ENTRIES':'3','RECOMMEND_CACHE_TTL_SECONDS':'2.5'}):
            stats=RecommendationCache.from_env().snapshot()
        self.assertEqual((stats['max_entries'],stats['ttl_seconds']),(3,2.5))
        for key,value in (('RECOMMEND_CACHE_MAX_ENTRIES','private-config'),('RECOMMEND_CACHE_TTL_SECONDS','nan')):
            with patch.dict(os.environ,{key:value}),self.assertRaises(ValueError) as error:
                RecommendationCache.from_env()
            self.assertNotIn(value,str(error.exception))

    def test_invalid_writes_or_invalidation_do_not_change_existing_cache(self):
        self.cache['a']=[1]
        before=self.cache.snapshot()
        for key,value in (('',[]),(True,[]),('b',{})):
            with self.assertRaises(ValueError):
                self.cache[key]=value
        with self.assertRaises(ValueError):
            self.cache.invalidate('private-reason')
        self.assertEqual(self.cache.snapshot(),before)
        del self.cache['a']
        with self.assertRaises(KeyError):
            del self.cache['a']

    def test_statistics_schema_rejects_inconsistent_capacity_generation_and_outer_size(self):
        self.cache['a']=[1]
        valid=self.cache.snapshot()
        CacheStats(**valid)
        for key,value in (('size',3),('generation',1),('last_invalidation','manual'),('hits',True),('misses',-1)):
            with self.subTest(key=key),self.assertRaises(ValidationError):
                CacheStats(**{**valid,key:value})
        with self.assertRaises(ValidationError):
            StatsResponse(users=1,items=1,interactions=1,llm_backend='mock',llm_model='mock',
                          warm_sec=None,cache_size=0,cache=valid)


class CacheIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.runtime.cleanup)
        with patch.dict(os.environ,{'CAMPUS_DB_PATH':str(Path(cls.runtime.name)/'cache.sqlite3'),'LLM_BACKEND':'mock'}):
            cls.api=import_module('app.main')

    def setUp(self):
        self.clock=Clock()
        self.cache=RecommendationCache(2,10,clock=self.clock)
        self.model=self.api.RC.ItemKNN(topk=30).fit(self.api.R)
        self.store=Mock()
        self.store.list_items.return_value=[]
        self.store.content_version.return_value=('a'*32,0)
        self.store.snapshot_items.return_value=(('a'*32,0),[])
        self.store.count.return_value=0
        self.store.add.return_value={'item_id':'p00000001'}
        self.engine=patch.dict(self.api.ENGINE,{'rec':self.model,'cache':self.cache,'llm':LLMClient(backend='mock'),
                                               'audit':[],'moderation_policy':ModerationPolicy(backoff=0)})
        self.engine.start()
        self.addCleanup(self.engine.stop)
        self.store_patch=patch.object(self.api,'STORE',self.store)
        self.store_patch.start()
        self.addCleanup(self.store_patch.stop)

    def test_miss_hit_expiry_preserve_exact_ranking_scores_and_explanations(self):
        with patch.object(self.model,'score',wraps=self.model.score) as score:
            first=self.api.recommend('u0100',3)
            self.assertEqual(score.call_count,2)
            second=self.api.recommend('u0100',3)
            self.assertEqual(first,second)
            self.assertEqual(score.call_count,2)
            first[0]['reason']='caller mutation'
            first[0]['evidence']['sources'].clear()
            self.assertEqual(second,self.api.recommend('u0100',3))
            self.clock.now=10
            self.assertEqual(second,self.api.recommend('u0100',3))
            self.assertEqual(score.call_count,4)
        stats=self.cache.snapshot()
        self.assertEqual((stats['hits'],stats['misses'],stats['sets'],stats['expirations']),(2,2,2,1))

    def test_failed_recommendation_validation_never_populates_real_cache(self):
        from ml.recommendation_explanations import new_content_explanation
        with patch.object(self.api,'ItemKNNEvidence') as factory:
            factory.return_value.explain.return_value=new_content_explanation(0)
            with self.assertRaises(self.api.HTTPException) as error:
                self.api.recommend('u0100',3)
        self.assertEqual(error.exception.status_code,503)
        self.assertEqual(self.cache.snapshot()['sets'],0)
        self.assertEqual(self.cache.snapshot()['size'],0)
        self.assertEqual(self.cache.snapshot()['misses'],1)

    def test_user_and_k_isolation_with_lru_capacity(self):
        a=self.api.recommend('u0100',3)
        b=self.api.recommend('u0100',5)
        self.assertEqual(a,b[:3])
        self.api.recommend('u0320',3)
        self.assertNotIn('u0100:3',self.cache)
        self.assertIn('u0100:5',self.cache)
        self.assertIn('u0320:3',self.cache)
        self.assertEqual(self.cache.snapshot()['evictions'],1)

    def test_empty_result_is_a_cache_hit_and_unknown_user_does_not_touch_cache(self):
        self.assertEqual(self.api.recommend('u0001',100),[])
        with patch.object(self.model,'score',side_effect=AssertionError('Cached empty result')):
            self.assertEqual(self.api.recommend('u0001',100),[])
        before=self.cache.snapshot()
        with self.assertRaises(self.api.HTTPException):
            self.api.recommend('unknown',3)
        self.assertEqual(self.cache.snapshot(),before)

    def test_publication_invalidates_only_after_successful_storage_and_keeps_counters(self):
        self.api.recommend('u0100',3)
        before=self.cache.snapshot()
        self.store.add.side_effect=sqlite3.OperationalError('synthetic failure')
        with self.assertRaises(self.api.HTTPException):
            self.api.publish(PublishBody(user_id='u0100',text='图书馆一起自习'))
        self.assertEqual(self.cache.snapshot(),before)
        self.store.add.side_effect=None
        result=self.api.publish(PublishBody(user_id='u0100',text='图书馆一起自习'))
        self.assertTrue(result['published'])
        after=self.cache.snapshot()
        self.assertEqual(after['size'],0)
        self.assertEqual(after['invalidations'],before['invalidations']+1)
        self.assertEqual(after['invalidated_entries'],before['invalidated_entries']+1)
        self.assertEqual(after['last_invalidation'],'publication')
        self.assertEqual(after['misses'],before['misses'])

    def test_blocked_and_degraded_results_leave_cache_snapshot_unchanged(self):
        self.api.recommend('u0100',3)
        before=self.cache.snapshot()
        self.assertFalse(self.api.publish(PublishBody(user_id='u0100',text='加微信购买代写服务'))['published'])
        remote=LLMClient(backend='local')
        with patch.dict(self.api.ENGINE,{'llm':remote,'moderation_policy':ModerationPolicy(max_attempts=1,fallback='mock')}), \
                patch('ml.llm_client._post_json',side_effect=TimeoutError()):
            result=self.api.publish(PublishBody(user_id='u0100',text='图书馆一起自习'))
        self.assertEqual(result['moderation']['status'],'review_required')
        self.assertEqual(self.cache.snapshot(),before)
        self.store.add.assert_not_called()

    def test_model_refresh_invalidates_and_fit_failure_preserves_previous_model_and_cache(self):
        self.api.recommend('u0100',3)
        before=self.cache.snapshot()
        with patch.object(self.api.RC.ItemKNN,'fit',side_effect=ValueError('synthetic training failure')):
            with self.assertRaises(ValueError):
                self.api._warm()
        self.assertIs(self.api.ENGINE['rec'],self.model)
        self.assertEqual(self.cache.snapshot(),before)
        self.api._warm()
        after=self.cache.snapshot()
        self.assertEqual(after['size'],0)
        self.assertEqual(after['last_invalidation'],'model_refresh')
        self.assertEqual(after['generation'],before['generation']+1)

    def test_stats_are_consistent_detached_and_do_not_expose_keys_or_content(self):
        self.api.recommend('u0100',3)
        stats=self.api.stats()
        StatsResponse(**stats)
        self.assertEqual(stats['cache_size'],stats['cache']['size'])
        self.assertNotIn('u0100',str(stats['cache']))
        stats['cache']['hits']=999
        self.assertEqual(self.api.stats()['cache']['hits'],0)
        self.clock.now=10
        stats=self.api.stats()
        self.assertEqual(stats['cache_size'],0)
        self.assertEqual(stats['cache']['expirations'],1)


if __name__=='__main__':
    unittest.main()
