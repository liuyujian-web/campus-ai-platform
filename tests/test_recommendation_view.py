"""Feed actual live recommendation dictionaries through the shipped JS renderer."""
from importlib import import_module
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from app.store import PublicationStore
from app.recommendation_cache import RecommendationCache


ROOT=Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which('node'),'Node is required for the real-payload renderer bridge.')
class RecommendationViewBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.runtime.cleanup)
        with patch.dict(os.environ,{'CAMPUS_DB_PATH':str(Path(cls.runtime.name)/'import.sqlite3'),'LLM_BACKEND':'mock'}):
            cls.api=import_module('app.main')

    def test_all_users_and_real_new_post_render_without_mutation_or_false_unavailable(self):
        store=PublicationStore(Path(self.runtime.name)/'view.sqlite3')
        cache=RecommendationCache(max_entries=512,ttl_seconds=3600)
        model=self.api.RC.ItemKNN(topk=30).fit(self.api.R)
        with patch.dict(self.api.ENGINE,{'rec':model,'cache':cache}),patch.object(self.api,'STORE',store):
            groups=[self.api.recommend(user['user_id'],10) for user in self.api.DATA['users']]
            baseline_count=sum(map(len,groups))
            self.assertEqual(baseline_count,3079)
            original=self.api.recommend('u0100',10)
            self.assertEqual(self.api.recommend('u0100',10),original)
            groups.append(original)
            item=store.add('u0100','真实新内容 <img src=x onerror=alert(1)>','课程资料')
            new_rows=self.api.recommend('u0001',10)
            self.assertEqual(new_rows[0]['item_id'],item['item_id'])
            self.assertEqual(new_rows[0]['evidence']['status'],'new_content')
            groups.append(new_rows)
        serialized=json.dumps(groups,ensure_ascii=False,allow_nan=False)
        result=subprocess.run(['node',str(ROOT/'tests/test_recommendation_view.cjs'),'--stdin'],input=serialized,
                              cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
        checked=json.loads(result.stdout)
        self.assertEqual(checked['rendered'],sum(map(len,groups)))
        self.assertEqual(set(checked['states']),{'supported','no_history','new_content'})
        self.assertEqual(json.dumps(groups,ensure_ascii=False,allow_nan=False),serialized)


if __name__=='__main__':
    unittest.main()
