"""Persistent revisions, snapshot isolation and recommendation invalidation."""
from importlib import import_module
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from app.store import PublicationStore
from app.recommendation_cache import RecommendationCache
from app.schemas import StatsResponse, PublishBody


class PersistentRevisionTests(unittest.TestCase):
    def setUp(self):
        self.runtime=tempfile.TemporaryDirectory()
        self.addCleanup(self.runtime.cleanup)
        self.path=Path(self.runtime.name)/'posts.sqlite3'
        self.store=PublicationStore(self.path)

    def test_reopen_and_independent_stores_share_committed_version(self):
        initial=self.store.content_version()
        self.assertEqual(initial[1],0)
        other=PublicationStore(self.path)
        self.assertEqual(other.content_version(),initial)
        item=other.add('u0100','共享版本发布测试','课程资料')
        self.assertEqual(self.store.content_version(),(initial[0],1))
        self.assertEqual(self.store.snapshot_items(),((initial[0],1),[item]))
        self.assertEqual(PublicationStore(self.path).content_version(),(initial[0],1))

    def test_sql_insert_update_delete_and_rollback_are_transactional(self):
        identity,_=self.store.content_version()
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("INSERT INTO publications(owner_id,text,category,created_ts) VALUES ('u0100','直接写入测试','课程资料',0)")
        self.assertEqual(self.store.content_version(),(identity,1))
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("UPDATE publications SET text='修改正文测试'")
        self.assertEqual(self.store.content_version(),(identity,2))
        with self.assertRaises(sqlite3.IntegrityError):
            with closing(sqlite3.connect(self.path)) as connection, connection:
                connection.execute('DELETE FROM publications')
                connection.execute("INSERT INTO publications(owner_id,text,category,created_ts) VALUES ('u0100','','课程资料',0)")
        self.assertEqual(self.store.content_version(),(identity,2))
        self.assertEqual(self.store.list_items()[0]['text'],'修改正文测试')
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute('DELETE FROM publications')
        self.assertEqual(self.store.snapshot_items(),((identity,3),[]))

    def test_failed_add_does_not_advance_revision(self):
        before=self.store.content_version()
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.add('u0100','','课程资料')
        self.assertEqual(self.store.content_version(),before)

    def test_legacy_database_migration_preserves_rows_and_is_idempotent(self):
        legacy=Path(self.runtime.name)/'legacy.sqlite3'
        with closing(sqlite3.connect(legacy)) as connection, connection:
            connection.execute('CREATE TABLE publications (id INTEGER PRIMARY KEY AUTOINCREMENT, owner_id TEXT NOT NULL, text TEXT NOT NULL, category TEXT NOT NULL, created_ts REAL NOT NULL)')
            connection.execute("INSERT INTO publications VALUES (7,'u0100','历史内容不能丢失','课程资料',123)")
        store=PublicationStore(legacy)
        initial,items=store.snapshot_items()
        self.assertEqual(initial[1],0)
        self.assertEqual((items[0]['item_id'],items[0]['text'],items[0]['created_ts']),
                         ('p00000007','历史内容不能丢失',123))
        store=PublicationStore(legacy)
        self.assertEqual(store.content_version(),initial)
        self.assertEqual(store.add('u0100','迁移后继续发布','课程资料')['item_id'],'p00000008')
        self.assertEqual(store.content_version(),(initial[0],1))

    def test_different_databases_have_distinct_identity_at_same_revision(self):
        other=PublicationStore(Path(self.runtime.name)/'other.sqlite3')
        self.assertEqual(self.store.content_version()[1],other.content_version()[1])
        self.assertNotEqual(self.store.content_version()[0],other.content_version()[0])

    def test_version_and_rows_share_one_snapshot_despite_interleaved_commit(self):
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute('PRAGMA journal_mode=WAL')
        original=self.store._content_version
        before=self.store.content_version()
        def read_then_write(connection):
            version=original(connection)
            PublicationStore(self.path).add('u0100','读取期间另行发布','课程资料')
            return version
        with patch.object(self.store,'_content_version',side_effect=read_then_write):
            version,items=self.store.snapshot_items()
        self.assertEqual((version,items),(before,[]))
        self.assertEqual(self.store.content_version(),(before[0],before[1]+1))
        self.assertEqual(len(self.store.list_items()),1)

    def test_missing_revision_fails_instead_of_fabricating_zero(self):
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute('DELETE FROM publication_revision')
        with self.assertRaises(sqlite3.DatabaseError):
            self.store.content_version()
        with self.assertRaises(sqlite3.DatabaseError):
            self.store.snapshot_items()


class VersionedCacheTests(unittest.TestCase):
    def test_initial_binding_change_and_same_version_counters(self):
        cache=RecommendationCache()
        cache.synchronize_content_version(('a'*32,0))
        self.assertEqual(cache.snapshot()['invalidations'],0)
        cache['u:1']=[{'title':'old'}]
        before=cache.snapshot()
        cache.synchronize_content_version(('a'*32,0))
        self.assertEqual(cache.snapshot(),before)
        cache.synchronize_content_version(('a'*32,1))
        self.assertEqual(cache.snapshot()['size'],0)
        self.assertEqual(cache.snapshot()['invalidated_entries'],1)
        self.assertEqual(cache.snapshot()['last_invalidation'],'content_revision')
        self.assertEqual(cache.snapshot()['content_revision'],1)
        self.assertNotIn('a'*32,str(cache.snapshot()))

    def test_database_identity_prevents_same_counter_reuse(self):
        cache=RecommendationCache()
        cache.synchronize_content_version(('a'*32,1))
        cache['u:1']=[1]
        cache.synchronize_content_version(('b'*32,1))
        self.assertEqual(cache.snapshot()['size'],0)
        self.assertEqual(cache.snapshot()['invalidations'],1)

    def test_publication_unbinds_without_duplicate_invalidation_on_next_read(self):
        cache=RecommendationCache()
        cache.synchronize_content_version(('a'*32,0))
        cache['u:1']=[1]
        cache.invalidate('publication')
        self.assertIsNone(cache.snapshot()['content_revision'])
        cache.synchronize_content_version(('a'*32,2))
        self.assertEqual(cache.snapshot()['invalidations'],1)
        self.assertEqual(cache.snapshot()['last_invalidation'],'publication')
        self.assertEqual(cache.snapshot()['content_revision'],2)

    def test_unbound_populated_cache_is_invalidated_and_bad_versions_preserve_state(self):
        cache=RecommendationCache()
        cache['u:1']=[1]
        cache.synchronize_content_version(('a'*32,0))
        self.assertEqual(cache.snapshot()['size'],0)
        before=cache.snapshot()
        for version in (None,('a'*32,-1),('a'*32,True),('short',0),['a'*32,0]):
            with self.subTest(version=version),self.assertRaises(ValueError):
                cache.synchronize_content_version(version)
        self.assertEqual(cache.snapshot(),before)


class RecommendationVersionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.runtime.cleanup)
        with patch.dict(os.environ,{'CAMPUS_DB_PATH':str(Path(cls.runtime.name)/'import.sqlite3'),'LLM_BACKEND':'mock'}):
            cls.api=import_module('app.main')

    def setUp(self):
        self.directory=tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.store=PublicationStore(Path(self.directory.name)/'posts.sqlite3')
        self.cache=RecommendationCache()
        self.model=self.api.RC.ItemKNN(topk=30).fit(self.api.R)
        engine=patch.dict(self.api.ENGINE,{'rec':self.model,'cache':self.cache,'audit':[],
                                         'llm':self.api.llm_client.LLMClient(backend='mock')})
        engine.start()
        self.addCleanup(engine.stop)
        store_patch=patch.object(self.api,'STORE',self.store)
        store_patch.start()
        self.addCleanup(store_patch.stop)

    def test_external_insert_update_delete_each_invalidate_before_hit(self):
        self.assertEqual(self.api.recommend('u0001',10),[])
        other=PublicationStore(self.store.path)
        item=other.add('u0100','其他连接发布的新内容','课程资料')
        self.assertEqual(self.api.recommend('u0001',10)[0]['title'],item['title'])
        with closing(sqlite3.connect(self.store.path)) as connection, connection:
            connection.execute("UPDATE publications SET text='已修改的公开正文'")
        self.assertEqual(self.api.recommend('u0001',10)[0]['title'],'已修改的公开正文')
        with closing(sqlite3.connect(self.store.path)) as connection, connection:
            connection.execute('DELETE FROM publications')
        self.assertEqual(self.api.recommend('u0001',10),[])
        self.assertEqual(self.cache.snapshot()['invalidations'],3)
        self.assertEqual(self.cache.snapshot()['content_revision'],3)
        StatsResponse(**self.api.stats())

    def test_cache_hit_checks_database_and_never_serves_when_check_fails(self):
        self.api.recommend('u0001',10)
        before=self.cache.snapshot()
        with patch.object(self.store,'content_version',side_effect=sqlite3.OperationalError('private database path')):
            with self.assertRaises(self.api.HTTPException) as error:
                self.api.recommend('u0001',10)
        self.assertEqual((error.exception.status_code,error.exception.detail),(503,'publication storage unavailable'))
        self.assertEqual(self.cache.snapshot(),before)
        self.assertEqual(self.api.recommend('u0001',10),[])

    def test_failed_snapshot_is_not_cached_and_recovery_reads_new_content(self):
        with patch.object(self.store,'snapshot_items',side_effect=sqlite3.OperationalError('private detail')):
            with self.assertRaises(self.api.HTTPException) as error:
                self.api.recommend('u0001',10)
        self.assertEqual(error.exception.status_code,503)
        self.assertEqual(self.cache.snapshot()['sets'],0)
        self.assertEqual(self.cache.snapshot()['size'],0)
        self.store.add('u0100','恢复读取后的内容','课程资料')
        self.assertEqual(self.api.recommend('u0001',10)[0]['title'],'恢复读取后的内容')

    def test_commit_between_version_check_and_snapshot_uses_snapshot_version(self):
        original=self.store.snapshot_items
        def publish_then_snapshot():
            self.store.add('u0100','版本检查之后发布','课程资料')
            return original()
        with patch.object(self.store,'snapshot_items',side_effect=publish_then_snapshot):
            rows=self.api.recommend('u0001',10)
        self.assertEqual(rows[0]['title'],'版本检查之后发布')
        self.assertEqual(self.cache.snapshot()['content_revision'],1)
        with patch.object(self.store,'snapshot_items',side_effect=AssertionError('Expected valid hit')):
            self.assertEqual(self.api.recommend('u0001',10),rows)

    def test_commit_during_scoring_does_not_relabel_old_snapshot_as_new(self):
        score=self.model.score
        def score_then_commit(matrix):
            if self.store.count()==0:
                self.store.add('u0100','计算期间新发布内容','课程资料')
            return score(matrix)
        with patch.object(self.model,'score',side_effect=score_then_commit):
            self.assertEqual(self.api.recommend('u0001',10),[])
        self.assertEqual(self.cache.snapshot()['content_revision'],0)
        self.assertEqual(self.api.recommend('u0001',10)[0]['title'],'计算期间新发布内容')
        self.assertEqual(self.cache.snapshot()['content_revision'],1)

    def test_successful_publish_does_not_read_version_after_commit(self):
        self.api.recommend('u0001',10)
        with patch.object(self.store,'content_version',side_effect=AssertionError('No post-commit read')):
            result=self.api.publish(PublishBody(user_id='u0100',text='正常发布无需额外读库'))
        self.assertTrue(result['published'])
        self.assertIsNone(self.cache.snapshot()['content_revision'])
        self.assertEqual(self.store.count(),1)
        self.assertEqual(self.api.recommend('u0001',10)[0]['item_id'],result['item_id'])
        self.assertEqual(self.cache.snapshot()['invalidations'],1)


if __name__=='__main__':
    unittest.main()
