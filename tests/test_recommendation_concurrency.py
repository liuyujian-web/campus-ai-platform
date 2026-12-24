"""Bounded, event-controlled interleavings of real recommendation/store code."""
from concurrent.futures import Future
from contextlib import ExitStack
from importlib import import_module
import os
from pathlib import Path
import sqlite3
import tempfile
from threading import Barrier, Event, Lock, Thread, local
import time
import unittest
from unittest.mock import patch

from app.recommendation_cache import RecommendationCache
from app.schemas import PublishBody, Recommendation, StatsResponse
from app.store import PublicationStore
from ml.moderation_contract import ModerationUnavailableError
from ml.moderation_policy import ModerationPolicy


TIMEOUT=10


class ObservedLock:
    """Delegate to the real application RLock, recording attempts and entry order."""
    def __init__(self,lock,roles):
        self.lock,self.roles=lock,roles
        self.guard=Lock()
        self.attempts={}
        self.entries=[]

    def watch(self,role):
        with self.guard:
            return self.attempts.setdefault(role,Event())

    def __enter__(self):
        role=getattr(self.roles,'name','main')
        self.watch(role).set()
        self.lock.acquire()
        with self.guard:
            self.entries.append(role)
        return self

    def __exit__(self,*error):
        self.lock.release()


class RecommendationConcurrencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.runtime.cleanup)
        with patch.dict(os.environ,{'CAMPUS_DB_PATH':str(Path(cls.runtime.name)/'import.sqlite3'),
                                    'LLM_BACKEND':'mock'}):
            cls.api=import_module('app.main')

    def setUp(self):
        self.directory=tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.context=ExitStack()
        self.addCleanup(self.context.close)
        self.store=PublicationStore(Path(self.directory.name)/'posts.sqlite3')
        self.cache=RecommendationCache(ttl_seconds=3600)
        self.model=self.api.RC.ItemKNN(topk=30).fit(self.api.R)
        self.roles=local()
        self.lock=ObservedLock(self.api.STATE_LOCK,self.roles)
        self.context.enter_context(patch.dict(self.api.ENGINE,{
            'rec':self.model,'cache':self.cache,'audit':[],
            'llm':self.api.llm_client.LLMClient(backend='mock'),
            'moderation_policy':ModerationPolicy(max_attempts=1,backoff=0)}))
        self.context.enter_context(patch.object(self.api,'STORE',self.store))
        self.context.enter_context(patch.object(self.api,'STATE_LOCK',self.lock))
        self.releases,self.barriers,self.workers=[],[],[]
        # Release every gate and join workers before restoring patches/deleting DBs.
        self.addCleanup(self.stop_workers)

    def stop_workers(self):
        for release in self.releases:
            release.set()
        for barrier in self.barriers:
            barrier.abort()
        deadline=time.monotonic()+TIMEOUT
        for thread,_ in self.workers:
            thread.join(max(0,deadline-time.monotonic()))
        self.assertFalse([thread.name for thread,_ in self.workers if thread.is_alive()],
                         'Workers did not stop after gate release.')

    def spawn(self,role,call,*args):
        future=Future()
        def run():
            self.roles.name=role
            future.set_running_or_notify_cancel()
            try:
                future.set_result(call(*args))
            except BaseException as error:
                future.set_exception(error)
        thread=Thread(target=run,name=role,daemon=True)
        self.workers.append((thread,future))
        thread.start()
        return future

    def gate(self):
        entered,release=Event(),Event()
        self.releases.append(release)
        return entered,release

    def wait(self,event):
        self.assertTrue(event.wait(TIMEOUT),'Expected worker checkpoint was not reached.')

    def barrier(self,count):
        barrier=Barrier(count,timeout=TIMEOUT)
        self.barriers.append(barrier)
        return barrier

    def result(self,future):
        return future.result(timeout=TIMEOUT)

    def publish(self,text='并发发布学习交流内容'):
        return self.api.publish(PublishBody(user_id='u0100',text=text))

    def hold_score(self,role='reader'):
        entered,release=self.gate()
        original=self.model.score
        def score(matrix):
            if getattr(self.roles,'name',None)==role and matrix.shape==self.api.R.shape:
                entered.set()
                self.wait(release)
            return original(matrix)
        mocked=self.context.enter_context(patch.object(self.model,'score',side_effect=score))
        return entered,release,mocked

    def assert_entered_before(self,first,second):
        self.assertLess(self.lock.entries.index(first),self.lock.entries.index(second))

    def test_simultaneous_cold_same_key_computes_once_and_returns_detached_results(self):
        start=self.barrier(8)
        score=self.context.enter_context(patch.object(self.model,'score',wraps=self.model.score))
        def read():
            start.wait()
            return self.api.recommend('u0100',3)
        rows=[self.result(f) for f in [self.spawn(f'reader-{i}',read) for i in range(8)]]
        self.assertTrue(all(row==rows[0] for row in rows))
        self.assertEqual(score.call_count,2)  # scores + identity probes, one miss
        self.assertEqual(len({id(row) for row in rows}),8)
        rows[0][0]['evidence']['sources'].clear()
        self.assertTrue(rows[1][0]['evidence']['sources'])
        self.assertEqual(self.api.recommend('u0100',3),rows[1])
        stats=self.cache.snapshot()
        self.assertEqual((stats['misses'],stats['hits'],stats['sets']),(1,8,1))

    def test_concurrent_user_and_k_keys_preserve_exact_reference_results(self):
        keys=[('u0100',3),('u0100',5),('u0320',3),('u0001',10)]
        expected={key:self.api.recommend(*key) for key in keys}
        self.cache.clear()
        before=self.cache.snapshot()
        start=self.barrier(8)
        def read(key):
            start.wait()
            return key,self.api.recommend(*key)
        results=[self.result(f) for f in [self.spawn(f'reader-{i}',read,keys[i%4]) for i in range(8)]]
        for key,rows in results:
            self.assertEqual(rows,expected[key])
            for row in rows:
                Recommendation(**row)
        after=self.cache.snapshot()
        self.assertEqual(after['sets']-before['sets'],4)
        self.assertEqual(after['hits']-before['hits'],4)
        self.assertEqual(after['size'],4)

    def test_reader_finishes_old_snapshot_before_publication_invalidates_it(self):
        entered,release,_=self.hold_score()
        reader=self.spawn('reader',self.api.recommend,'u0001',10)
        self.wait(entered)
        publisher=self.spawn('publisher',self.publish)
        self.wait(self.lock.watch('publisher'))
        release.set()
        self.assertEqual(self.result(reader),[])
        result=self.result(publisher)
        self.assertTrue(result['published'])
        self.assert_entered_before('reader','publisher')
        self.assertEqual((self.cache.snapshot()['sets'],self.cache.snapshot()['size']),(1,0))
        self.assertEqual(self.cache.snapshot()['invalidated_entries'],1)
        self.assertEqual(self.api.recommend('u0001',10)[0]['item_id'],result['item_id'])

    def test_committed_publication_invalidates_before_waiting_reader_and_stats_enter(self):
        self.assertEqual(self.api.recommend('u0001',10),[])
        entered,release=self.gate()
        original=self.store.add
        def commit_then_wait(*args):
            item=original(*args)
            entered.set()
            self.wait(release)
            return item
        self.context.enter_context(patch.object(self.store,'add',side_effect=commit_then_wait))
        publisher=self.spawn('publisher',self.publish)
        self.wait(entered)
        # An independent connection sees the commit while local cache is still old.
        self.assertEqual(PublicationStore(self.store.path).content_version()[1],1)
        self.assertEqual(self.cache.snapshot()['size'],1)
        reader=self.spawn('reader',self.api.recommend,'u0001',10)
        observer=self.spawn('observer',self.api.stats)
        self.wait(self.lock.watch('reader'))
        self.wait(self.lock.watch('observer'))
        release.set()
        item=self.result(publisher)
        self.assertEqual(self.result(reader)[0]['item_id'],item['item_id'])
        stats=self.result(observer)
        StatsResponse(**stats)
        self.assertEqual(stats['items'],self.api.N_I+1)
        self.assertEqual(stats['cache']['generation'],1)
        self.assert_entered_before('publisher','reader')
        self.assert_entered_before('publisher','observer')

    def test_slow_blocked_moderation_does_not_hold_recommendation_lock(self):
        self.api.recommend('u0001',10)
        before=self.cache.snapshot()
        entered,release=self.gate()
        original=self.api.run_moderation
        def moderate(*args):
            entered.set()
            self.wait(release)
            return original(*args)
        self.context.enter_context(patch.object(self.api,'run_moderation',side_effect=moderate))
        publisher=self.spawn('publisher',self.publish,'加微信购买代写服务')
        self.wait(entered)
        # Positive completion before releasing moderation demonstrates lock scope.
        self.assertEqual(self.result(self.spawn('reader',self.api.recommend,'u0001',10)),[])
        release.set()
        self.assertFalse(self.result(publisher)['published'])
        self.assert_entered_before('reader','publisher')
        after=self.cache.snapshot()
        self.assertEqual(after,{**before,'hits':before['hits']+1})
        self.assertEqual(self.store.count(),0)
        self.assertEqual(len(self.api.ENGINE['audit']),1)

    def test_rolled_back_publication_releases_waiting_reader_without_invalidation(self):
        self.api.recommend('u0001',10)
        before=self.cache.snapshot()
        entered,release=self.gate()
        def fail_after_insert(owner,text,category):
            with self.store._connection() as connection:
                connection.execute('INSERT INTO publications(owner_id,text,category,created_ts) VALUES (?,?,?,0)',
                                   (owner,text,category))
                entered.set()
                self.wait(release)
                raise sqlite3.OperationalError('synthetic transaction failure')
        self.context.enter_context(patch.object(self.store,'add',side_effect=fail_after_insert))
        publisher=self.spawn('publisher',self.publish)
        self.wait(entered)
        reader=self.spawn('reader',self.api.recommend,'u0001',10)
        self.wait(self.lock.watch('reader'))
        self.assertEqual(self.store.content_version()[1],0)  # uncommitted trigger is invisible
        release.set()
        with self.assertRaises(self.api.HTTPException) as error:
            self.result(publisher)
        self.assertEqual(error.exception.status_code,503)
        self.assertEqual(self.result(reader),[])
        self.assertEqual(self.cache.snapshot(),{**before,'hits':before['hits']+1})
        self.assertEqual(self.store.count(),0)
        self.assertEqual(self.store.content_version()[1],0)
        self.assertEqual(self.api.ENGINE['audit'],[])

    def test_failed_moderation_cannot_erase_another_publishers_success(self):
        entered,release=self.gate()
        original=self.api.run_moderation
        def moderate(client,text,policy):
            if text=='审核失败的并发请求':
                entered.set()
                self.wait(release)
                raise ModerationUnavailableError('synthetic_failure')
            return original(client,text,policy)
        self.context.enter_context(patch.object(self.api,'run_moderation',side_effect=moderate))
        failed=self.spawn('failed',self.publish,'审核失败的并发请求')
        self.wait(entered)
        approved=self.result(self.spawn('publisher',self.publish))
        self.assertEqual(self.result(self.spawn('reader',self.api.recommend,'u0001',10))[0]['item_id'],approved['item_id'])
        before=self.cache.snapshot()
        release.set()
        with self.assertRaises(self.api.HTTPException) as error:
            self.result(failed)
        self.assertEqual(error.exception.status_code,503)
        self.assertEqual(self.cache.snapshot(),before)
        self.assertEqual(self.store.count(),1)
        self.assertEqual(len(self.api.ENGINE['audit']),1)

    def test_model_replacement_waits_for_reader_then_invalidates_old_result(self):
        entered,release,_=self.hold_score()
        reader=self.spawn('reader',self.api.recommend,'u0100',3)
        self.wait(entered)
        warmer=self.spawn('warmer',self.api._warm)
        self.wait(self.lock.watch('warmer'))
        release.set()
        old_rows=self.result(reader)
        self.result(warmer)
        self.assert_entered_before('reader','warmer')
        self.assertIsNot(self.api.ENGINE['rec'],self.model)
        stats=self.cache.snapshot()
        self.assertEqual((stats['size'],stats['invalidated_entries']),(0,1))
        self.assertEqual(stats['last_invalidation'],'model_refresh')
        self.assertEqual(self.api.recommend('u0100',3),old_rows)

    def test_failed_fit_runs_outside_lock_and_preserves_live_model_and_cache(self):
        expected=self.api.recommend('u0100',3)
        before=self.cache.snapshot()
        entered,release=self.gate()
        def fail_fit(*args):
            entered.set()
            self.wait(release)
            raise ValueError('synthetic training failure')
        self.context.enter_context(patch.object(self.api.RC.ItemKNN,'fit',side_effect=fail_fit))
        warmer=self.spawn('warmer',self.api._warm)
        self.wait(entered)
        self.assertEqual(self.result(self.spawn('reader',self.api.recommend,'u0100',3)),expected)
        release.set()
        with self.assertRaises(ValueError):
            self.result(warmer)
        self.assertIs(self.api.ENGINE['rec'],self.model)
        self.assertEqual(self.cache.snapshot(),{**before,'hits':before['hits']+1})

    def test_external_thread_commit_during_scoring_is_seen_on_next_request(self):
        entered,release,_=self.hold_score()
        reader=self.spawn('reader',self.api.recommend,'u0001',10)
        self.wait(entered)
        external=PublicationStore(self.store.path)
        writer=self.spawn('external',external.add,'u0100','外部线程在评分期间提交','课程资料')
        item=self.result(writer)  # writer completes while reader holds the process lock
        release.set()
        self.assertEqual(self.result(reader),[])
        self.assertEqual(self.cache.snapshot()['content_revision'],0)
        self.assertEqual(self.api.recommend('u0001',10)[0]['item_id'],item['item_id'])
        self.assertEqual(self.cache.snapshot()['content_revision'],1)
        self.assertEqual(self.cache.snapshot()['last_invalidation'],'content_revision')

    def test_mixed_simultaneous_publish_read_block_and_storage_failure(self):
        original=self.store.add
        def add(owner,text,category):
            if text=='写库失败的并发请求':
                raise sqlite3.OperationalError('synthetic storage failure')
            return original(owner,text,category)
        self.context.enter_context(patch.object(self.store,'add',side_effect=add))
        start=self.barrier(10)
        def run(kind,index):
            start.wait()
            if kind=='read':
                return self.api.recommend('u0001',100)
            text={'blocked':'加微信购买代写服务','failed':'写库失败的并发请求'}.get(kind,f'并发发布学习内容{index}')
            return self.publish(text)
        jobs=[('approved',i) for i in range(4)]+[('read',i) for i in range(4)]+[('blocked',0),('failed',0)]
        futures=[(kind,self.spawn(f'{kind}-{i}',run,kind,i)) for kind,i in jobs]
        approved,reads=[],[]
        for kind,future in futures:
            if kind=='failed':
                with self.assertRaises(self.api.HTTPException) as error:
                    self.result(future)
                self.assertEqual(error.exception.status_code,503)
            elif kind=='approved':
                approved.append(self.result(future)['item_id'])
            elif kind=='blocked':
                self.assertFalse(self.result(future)['published'])
            else:
                reads.append(self.result(future))
        final=sorted(approved,reverse=True)
        self.assertEqual(len(set(final)),4)
        for rows in reads:
            ids=[row['item_id'] for row in rows]
            self.assertEqual(ids,final[-len(ids):] if ids else [])
        self.assertEqual([row['item_id'] for row in self.api.recommend('u0001',100)],final)
        self.assertEqual(self.store.content_version()[1],4)
        self.assertEqual(len(self.api.ENGINE['audit']),5)
        self.assertEqual(self.cache.snapshot()['invalidations'],4)
        StatsResponse(**self.api.stats())


class CacheContainerConcurrencyTests(unittest.TestCase):
    def test_parallel_writes_reads_invalidation_and_snapshots_preserve_bounds_and_counts(self):
        cache=RecommendationCache(max_entries=3,ttl_seconds=3600)
        start=Barrier(8,timeout=TIMEOUT)
        errors=[]
        guard=Lock()
        def worker(index):
            try:
                start.wait()
                for step in range(20):
                    key=f'{index}:{step}'
                    cache[key]=[{'nested':{'value':index}}]
                    value=cache.get(key)
                    if value is not None:
                        self.assertEqual(value[0]['nested']['value'],index)
                        value[0]['nested']['value']=-1
                    if index==0:
                        cache.invalidate('manual')
                    self.assertLessEqual(cache.snapshot()['size'],3)
            except BaseException as error:
                with guard:
                    errors.append(error)
        threads=[Thread(target=worker,args=(i,),daemon=True) for i in range(8)]
        for thread in threads:
            thread.start()
        deadline=time.monotonic()+TIMEOUT
        for thread in threads:
            thread.join(max(0,deadline-time.monotonic()))
        start.abort()
        self.assertFalse(any(thread.is_alive() for thread in threads),'Cache operations deadlocked.')
        if errors:
            raise errors[0]
        stats=cache.snapshot()
        self.assertEqual((stats['sets'],stats['invalidations'],stats['generation']),(160,20,20))
        self.assertEqual(stats['hits']+stats['misses'],160)
        self.assertEqual(stats['size']+stats['evictions']+stats['invalidated_entries'],160)


if __name__=='__main__':
    unittest.main()
