"""Numeric provenance, unsupported cases, live integration and report audit."""
from copy import deepcopy
from importlib import import_module
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from pydantic import ValidationError

from app.schemas import Recommendation, RecommendationEvidence
from app.store import PublicationStore
from ml.data import build_matrix, load_all
from ml.recommend import ItemKNN
from ml.recommendation_explanations import ItemKNNEvidence, new_content_explanation
from ml import recommendation_explanation_report as report_module


ROOT = Path(__file__).resolve().parents[1]


def arithmetic_fixture():
    R = np.array([[1.,2.,3.,4.,5.,0.],[0.]*6,[1.,0.,0.,0.,0.,0.]])
    S = np.zeros((6,6))
    S[:5,5] = [.1,.2,.3,.4,.5]
    items = [{'item_id':f'i{i+1:04d}','title':f'内容{i+1}'} for i in range(6)]
    return R,S,R @ S,items


def basis_fixture():
    R,S,scores,items = arithmetic_fixture()
    return ItemKNNEvidence(R,S,scores,items,topk=30)


class ContributionTests(unittest.TestCase):
    def test_hand_calculated_weighted_sum_top_three_and_omitted_remainder(self):
        result = basis_fixture().explain(0,5)
        e = result['evidence']
        self.assertEqual([s['item_id'] for s in e['sources']],['i0005','i0004','i0003'])
        np.testing.assert_allclose([s['contribution'] for s in e['sources']],[2.5,1.6,.9])
        self.assertAlmostEqual(e['raw_score'],5.5)
        self.assertAlmostEqual(e['reconstructed_score'],5.5)
        self.assertAlmostEqual(e['displayed_contribution_sum'],5.)
        self.assertAlmostEqual(e['omitted_contribution_sum'],.5)
        self.assertEqual((e['history_count'],e['positive_contribution_count']),(5,5))
        self.assertIn('另有2项',result['reason'])
        self.assertIn('不是喜好概率',result['reason'])
        RecommendationEvidence(**e)

    def test_identity_probe_uses_actual_row_pruning_not_column_or_raw_similarity(self):
        model = ItemKNN(topk=1)
        model.S_ = np.array([[0.,.8,.2],[.8,0.,.7],[.2,.7,0.]])
        R = np.array([[0.,0.,1.]])
        items = [{'item_id':str(i),'title':str(i)} for i in range(3)]
        kernel = model.score(np.eye(3))
        np.testing.assert_array_equal(kernel,[[0.,.8,0.],[.8,0.,0.],[0.,.7,0.]])
        basis = ItemKNNEvidence(R,kernel,model.score(R),items,topk=1)
        self.assertEqual(basis.explain(0,0)['evidence']['status'],'no_positive_contribution')
        e = basis.explain(0,1)['evidence']
        self.assertEqual(e['sources'][0]['similarity'],.7)
        self.assertEqual(e['raw_score'],.7)

    def test_equal_contributions_follow_canonical_history_column_order(self):
        R,S,scores,items = arithmetic_fixture()
        R[0,:5] = 1
        S[:5,5] = .5
        basis = ItemKNNEvidence(R,S,R @ S,items,topk=30)
        self.assertEqual([s['item_id'] for s in basis.explain(0,5)['evidence']['sources']],
                         ['i0001','i0002','i0003'])

    def test_zero_history_and_no_retained_contribution_are_distinct(self):
        basis = basis_fixture()
        for user,item,status in ((1,5,'no_history'),(2,1,'no_positive_contribution')):
            result = basis.explain(user,item)
            e = result['evidence']
            self.assertEqual(e['status'],status)
            self.assertEqual(e['sources'],[])
            self.assertEqual(e['raw_score'],0.)
            self.assertIn('暂无个性化依据',result['reason'])
            RecommendationEvidence(**e)

    def test_new_content_has_no_fabricated_personalized_source(self):
        for count in (0,10):
            result = new_content_explanation(count)
            e = result['evidence']
            self.assertEqual(e['history_count'],count)
            self.assertEqual((e['model'],e['status']),('new_content','new_content'))
            self.assertEqual(e['sources'],[])
            self.assertEqual(e['raw_score'],0.)
            self.assertIsNone(e['model_topk'])
            self.assertIn('暂无个性化依据',result['reason'])
            RecommendationEvidence(**e)
        for invalid in (-1,True,1.0):
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                new_content_explanation(invalid)

    def test_seen_or_out_of_range_candidate_is_rejected(self):
        basis = basis_fixture()
        for user,item in ((0,0),(-1,5),(3,5),(0,6),(True,5),(0,1.0)):
            with self.subTest(user=user,item=item),self.assertRaises(ValueError):
                basis.explain(user,item)

    def test_invalid_misaligned_or_unreproducible_inputs_fail_before_explanation(self):
        R,S,scores,items = arithmetic_fixture()
        bad = [(R[:,:2],S,scores,items),(R,S[:2,:2],scores,items),
               (R,S,scores+1,items),(R,-S,scores,items),(R,S,np.full_like(scores,np.nan),items),
               (R,S+np.eye(6),R @ (S+np.eye(6)),items),(R,S,scores,items[:-1]),
               (R,S,scores,[items[0]]*6)]
        for values in bad:
            with self.subTest(shapes=[getattr(v,'shape',None) for v in values]),self.assertRaises(ValueError):
                ItemKNNEvidence(*values,topk=30)
        for topk in (0,-1,True,1.5):
            with self.subTest(topk=topk),self.assertRaises(ValueError):
                ItemKNNEvidence(R,S,scores,items,topk=topk)

    def test_snapshot_owns_inputs_and_does_not_mutate_model_history_or_rng(self):
        R,S,scores,items = arithmetic_fixture()
        before = deepcopy((R,S,scores,items))
        np.random.seed(123)
        expected = np.random.random(3)
        np.random.seed(123)
        basis = ItemKNNEvidence(R,S,scores,items,topk=30)
        first = basis.explain(0,5)
        np.testing.assert_array_equal(np.random.random(3),expected)
        for value,saved in zip((R,S,scores),before[:3]):
            np.testing.assert_array_equal(value,saved)
        self.assertEqual(items,before[3])
        R[:]=0
        S[:]=0
        scores[:]=0
        items[0]['title']='changed'
        self.assertEqual(first,basis.explain(0,5))

    def test_structured_contract_rejects_fabricated_or_inconsistent_evidence(self):
        valid = basis_fixture().explain(0,5)['evidence']
        changes = [('raw_score',6.),('reconstructed_score',7.),('score_residual',1.),
                   ('displayed_contribution_sum',6.),('omitted_contribution_sum',1.),
                   ('positive_contribution_count',0),('history_count',2),('status','no_history'),
                   ('model','new_content'),('model_topk',None),('sources',[]),
                   ('raw_score',float('nan')),('history_count',True)]
        RecommendationEvidence(**valid)
        for key,value in changes:
            with self.subTest(key=key,value=value),self.assertRaises(ValidationError):
                RecommendationEvidence(**{**valid,key:value})
        for field in ('similarity','interaction','contribution'):
            invalid = deepcopy(valid)
            invalid['sources'][0][field] *= 2
            with self.subTest(field=field),self.assertRaises(ValidationError):
                RecommendationEvidence(**invalid)
        invalid = deepcopy(valid)
        invalid['sources'][1]['item_id']=invalid['sources'][0]['item_id']
        with self.assertRaises(ValidationError):
            RecommendationEvidence(**invalid)

    def test_response_rounding_and_self_evidence_are_checked(self):
        result = basis_fixture().explain(0,5)
        row = {'item_id':'i0006','title':'测试','category':'课程资料','score':5.5,**result}
        Recommendation(**row)
        with self.assertRaises(ValidationError):
            Recommendation(**{**row,'score':5.5001})
        with self.assertRaises(ValidationError):
            Recommendation(**{**row,'item_id':'i0005'})


class LiveExplanationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.runtime.cleanup)
        with patch.dict(os.environ,{'CAMPUS_DB_PATH':str(Path(cls.runtime.name)/'import.sqlite3'),'LLM_BACKEND':'mock'}):
            cls.api = import_module('app.main')

    def setUp(self):
        self.store = Mock()
        self.store.list_items.return_value = []
        self.store.content_version.return_value = ('a'*32,0)
        self.store.snapshot_items.return_value = (('a'*32,0),[])
        self.model = self.api.RC.ItemKNN(topk=30).fit(self.api.R)
        self.llm = Mock()
        self.llm.explain.side_effect = AssertionError('No generated facts')
        self.patch_engine = patch.dict(self.api.ENGINE,{'rec':self.model,'llm':self.llm,
                                                      'cache':self.api.RecommendationCache()})
        self.patch_store = patch.object(self.api,'STORE',self.store)
        self.patch_engine.start()
        self.patch_store.start()
        self.addCleanup(self.patch_store.stop)
        self.addCleanup(self.patch_engine.stop)

    def test_reasons_match_actual_top_candidates_and_cache_without_calling_llm(self):
        uid = 'u0100'
        i = 99
        scores = self.model.score(self.api.R)
        order = [int(j) for j in np.argsort(-scores[i],kind='stable') if self.api.R[i,j]==0][:10]
        rows = self.api.recommend(uid,10)
        self.assertEqual([r['item_id'] for r in rows],[self.api.DATA['items'][j]['item_id'] for j in order])
        for row,j in zip(rows,order):
            e = row['evidence']
            self.assertEqual(e['raw_score'],float(scores[i,j]))
            self.assertEqual(row['score'],round(float(scores[i,j]),4))
            self.assertEqual(e['model_topk'],30)
            for source in e['sources']:
                self.assertGreater(self.api.R[i,int(source['item_id'][1:])-1],0)
                self.assertIn(source['item_id'],row['reason'])
            self.assertNotIn('关注方向',row['reason'])
        with patch.object(self.model,'score',side_effect=AssertionError('Cache must serve same evidence')):
            self.assertEqual(rows,self.api.recommend(uid,10))
        self.llm.explain.assert_not_called()

    def test_zero_history_new_posts_use_real_store_order_and_clear_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            store = PublicationStore(Path(directory)/'posts.sqlite3')
            first = store.add('u0100','今晚图书馆一起自习','社群动态')
            second = store.add('u0101','明天图书馆一起复习','课程资料')
            with patch.object(self.api,'STORE',store):
                rows = self.api.recommend('u0320',10)
        self.assertEqual([r['item_id'] for r in rows[:2]],[second['item_id'],first['item_id']])
        for row in rows[:2]:
            self.assertEqual(row['evidence']['status'],'new_content')
            self.assertEqual(row['evidence']['sources'],[])
        for row in rows[2:]:
            self.assertEqual(row['evidence']['status'],'no_history')
            self.assertEqual(row['evidence']['sources'],[])
        self.assertEqual([r['item_id'] for r in rows[2:]],sorted(r['item_id'] for r in rows[2:]))

    def test_unsupported_model_or_inconsistent_score_returns_503_without_cache(self):
        with patch.dict(self.api.ENGINE,{'rec':object()}),self.assertRaises(self.api.HTTPException) as error:
            self.api.recommend('u0100',10)
        self.assertEqual(error.exception.status_code,503)
        score = self.model.score
        def inconsistent(matrix):
            values = score(matrix)
            if matrix.shape==self.api.R.shape:
                values[99,0] += 1
            return values
        with patch.object(self.model,'score',side_effect=inconsistent),self.assertRaises(self.api.HTTPException) as error:
            self.api.recommend('u0100',10)
        self.assertEqual(error.exception.status_code,503)
        self.assertEqual(self.api.ENGINE['cache'],{})

    def test_bad_generated_contract_never_enters_cache(self):
        with patch.object(self.api,'ItemKNNEvidence') as factory:
            factory.return_value.explain.return_value = new_content_explanation(0)
            with self.assertRaises(self.api.HTTPException) as error:
                self.api.recommend('u0100',10)
        self.assertEqual(error.exception.status_code,503)
        self.assertEqual(self.api.ENGINE['cache'],{})


class ExplanationReportTests(unittest.TestCase):
    def test_report_reproduces_and_all_sources_reconstruct_without_heldout_metrics(self):
        with patch('ml.ranking.evaluate_ranking',side_effect=AssertionError('No heldout metrics')):
            report = report_module.analyze_recommendation_explanations(ROOT/'data')
        self.assertTrue(report['ok'],report)
        self.assertEqual(report,json.loads((ROOT/'reports/recommendation_explanations.json').read_text(encoding='utf-8')))
        self.assertEqual(report_module.recommendation_explanations_markdown(report),
                         (ROOT/'reports/recommendation_explanations.md').read_text(encoding='utf-8'))
        data = load_all(ROOT/'data')
        R = build_matrix(data['inter'],320,60)
        model = ItemKNN(topk=30).fit(R)
        kernel = model.score(np.eye(60,dtype=R.dtype))
        count = 0
        for i,user in enumerate(report['analysis']['users']):
            self.assertEqual(user['user_id'],f'u{i+1:04d}')
            for row in user['recommendations']:
                count += 1
                j = int(row['item_id'][1:])-1
                self.assertEqual(R[i,j],0)
                e = row['evidence']
                RecommendationEvidence(**e)
                contributions = [(float(R[i,h])*float(kernel[h,j]),h) for h in range(60) if R[i,h]*kernel[h,j]>0]
                contributions.sort(key=lambda pair:(-pair[0],pair[1]))
                self.assertAlmostEqual(e['reconstructed_score'],math.fsum(c for c,h in contributions))
                self.assertEqual([s['item_id'] for s in e['sources']],[data['items'][h]['item_id'] for c,h in contributions[:3]])
                self.assertAlmostEqual(e['omitted_contribution_sum'],math.fsum(c for c,h in contributions[3:]))
                for source,(c,h) in zip(e['sources'],contributions):
                    self.assertEqual(source['title'],data['items'][h]['title'])
                    self.assertAlmostEqual(source['contribution'],c)
                    # Independently compute the unpruned cosine for this retained source.
                    cosine = float(R[:,h] @ R[:,j])/(math.sqrt(float(R[:,h] @ R[:,h]))*math.sqrt(float(R[:,j] @ R[:,j]))+1e-9)
                    self.assertAlmostEqual(source['similarity'],cosine,places=6)
        self.assertEqual(count,3079)
        self.assertEqual(report['analysis']['summary']['status_counts'],{'no_history':10,'supported':3069})

    def test_quality_or_score_failure_suppresses_partial_report(self):
        with patch.object(report_module,'check_data',return_value={'ok':False,'status':'fail'}), \
                patch.object(report_module,'load_all') as load:
            report = report_module.analyze_recommendation_explanations(ROOT/'data')
        load.assert_not_called()
        self.assertIsNone(report['analysis'])
        with patch.object(report_module.ItemKNN,'score',side_effect=FloatingPointError('private detail')):
            report = report_module.analyze_recommendation_explanations(ROOT/'data')
        self.assertFalse(report['ok'])
        self.assertIsNone(report['analysis'])
        self.assertNotIn('private detail',json.dumps(report))

    def test_misaligned_catalog_or_user_rows_fail_instead_of_mislabeling_evidence(self):
        for table in ('items','users'):
            data = load_all(ROOT/'data')
            data[table].reverse()
            with self.subTest(table=table),patch.object(report_module,'load_all',return_value=data):
                report = report_module.analyze_recommendation_explanations(ROOT/'data')
            self.assertFalse(report['ok'])
            self.assertIsNone(report['analysis'])

    def test_markdown_stable_after_sorted_json_roundtrip(self):
        report = json.loads((ROOT/'reports/recommendation_explanations.json').read_text(encoding='utf-8'))
        self.assertEqual(report_module.recommendation_explanations_markdown(report),
                         report_module.recommendation_explanations_markdown(json.loads(json.dumps(report,sort_keys=True))))

    def test_cli_preserves_original_csvs_and_all_existing_experiments_and_protects_sources(self):
        protected = list((ROOT/'data').glob('*.csv'))+[p for p in (ROOT/'reports').rglob('*')
                     if p.is_file() and p.name not in ('recommendation_explanations.json','recommendation_explanations.md')]
        before = [p.read_bytes() for p in protected]
        command = [sys.executable,str(ROOT/'scripts/analyze_recommendation_explanations.py'),'--data-dir',str(ROOT/'data')]
        with tempfile.TemporaryDirectory() as directory:
            output,markdown = Path(directory)/'explanations.json',Path(directory)/'explanations.md'
            result = subprocess.run([*command,'--output',str(output),'--markdown-output',str(markdown)],
                                    cwd=directory,capture_output=True,text=True,encoding='utf-8',timeout=30)
            self.assertEqual(result.returncode,0,result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report,json.loads(output.read_text(encoding='utf-8')))
            self.assertEqual(markdown.read_text(encoding='utf-8'),report_module.recommendation_explanations_markdown(report))
            alias = Path(directory)/'source.json'
            os.link(ROOT/'data/items.csv',alias)
            for flag in ('--output','--markdown-output'):
                for target in (ROOT/'data/items.csv',alias):
                    result = subprocess.run([*command,flag,str(target)],cwd=directory,capture_output=True,text=True,encoding='utf-8',timeout=15)
                    self.assertEqual(result.returncode,2,result.stderr)
        self.assertEqual(before,[p.read_bytes() for p in protected])


if __name__=='__main__':
    unittest.main()
