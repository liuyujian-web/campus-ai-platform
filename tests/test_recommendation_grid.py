"""Fixed grid, validation-only selection, source preservation and frozen audit."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ml import recommendation_grid as G
from ml.data import build_matrix, load_all
from ml.ranking import evaluate_ranking
from ml.train import _leave_out


ROOT = Path(__file__).resolve().parents[1]


def toy():
    return (np.array([[1,0,0,0,0],[0,1,1,0,0],[0,0,0,0,0]], dtype=np.float32),
            np.array([[0,1,0,0,0],[0,0,0,1,1],[1,0,0,0,0]], dtype=np.float32),
            np.array([[0,.4,0],[.4,0,.2],[0,.2,0]], dtype=np.float32))


class StubModel:
    def __init__(self, **params):
        self.params = params

    def fit(self, training, *graph):
        self.training = training.copy()
        return self

    def score(self, training):
        return np.zeros_like(training)


def stubs(model=StubModel):
    return patch.dict(G.MODELS, {name: model for name in ('popularity','itemknn','mf','socialmf')})


class CandidateTests(unittest.TestCase):
    def test_declared_grid_complete_unique_ordered_and_matched_core_configs(self):
        candidates = G.recommendation_candidates()
        self.assertEqual(len(candidates),36)
        self.assertEqual([r['candidate_id'] for r in candidates],[f'c{i:03d}' for i in range(1,37)])
        self.assertEqual(Counter(r['model'] for r in candidates),{'popularity':1,'itemknn':3,'mf':8,'socialmf':24})
        self.assertEqual(len({json.dumps([r['model'],r['params']],sort_keys=True) for r in candidates}),36)
        self.assertEqual(candidates[0],{'candidate_id':'c001','model':'popularity','params':{}})
        self.assertEqual([r['params']['topk'] for r in candidates[1:4]],[10,30,60])
        self.assertEqual(candidates[-1]['params'],{'k':16,'lr':.01,'lam':.05,'epochs':40,'seed':42,'alpha':.6})
        mf = [r['params'] for r in candidates if r['model']=='mf']
        for alpha in (0.,.3,.6):
            social = [{k:v for k,v in r['params'].items() if k!='alpha'} for r in candidates
                      if r['model']=='socialmf' and r['params']['alpha']==alpha]
            self.assertEqual(social,mf)

    def test_candidate_configurations_are_fresh_and_do_not_alias(self):
        candidates = G.recommendation_candidates()
        saved = deepcopy(candidates)
        candidates[4]['params']['lr']=99
        self.assertEqual(candidates[5],saved[5])
        self.assertEqual(G.recommendation_candidates(),saved)

    def test_every_candidate_fit_once_and_scores_receive_training_only(self):
        training, validation, W = toy()
        fit_calls, score_calls = [],[]
        owner = self
        class Probe(StubModel):
            def fit(self, actual, *graph):
                np.testing.assert_array_equal(actual,training)
                self.n = len(fit_calls)
                fit_calls.append((dict(self.params),len(graph)))
                if graph:
                    np.testing.assert_array_equal(graph[0],W)
                return self
            def score(self, actual):
                np.testing.assert_array_equal(actual,training)
                score_calls.append(self.n)
                owner.assertEqual(len(fit_calls),len(score_calls))
                return np.zeros_like(actual)
        before = [a.copy() for a in (training,validation,W)]
        with stubs(Probe):
            grid = G.evaluate_recommendation_grid(training,validation,W)
        self.assertEqual([p for p,n in fit_calls],[r['params'] for r in G.recommendation_candidates()])
        self.assertEqual([n for p,n in fit_calls],[0]*12+[1]*24)
        self.assertEqual(score_calls,list(range(36)))
        self.assertEqual(grid['candidate_count'],36)
        self.assertFalse(grid['selection']['refit'])
        self.assertFalse(grid['selection']['historical_holdout_evaluated'])
        self.assertFalse(grid['selection']['new_independent_final_test_available'])
        for value, original in zip((training,validation,W),before):
            np.testing.assert_array_equal(value,original)

    def test_unrounded_precision_then_macro_recall_then_first_declaration(self):
        training, validation, W = toy()
        audit = evaluate_ranking(training,validation,np.zeros_like(training),10)
        evaluations = [deepcopy(audit) for _ in range(36)]
        for value in evaluations:
            value['overall'].update(precision_at_k=.2000001, recall_macro=.3)
        evaluations[1]['overall'].update(precision_at_k=.2000002, recall_macro=.2)
        evaluations[2]['overall'].update(precision_at_k=.2000002, recall_macro=.4)
        evaluations[3]['overall'].update(precision_at_k=.2000002, recall_macro=.4)
        with stubs(), patch.object(G,'evaluate_ranking',side_effect=[audit,*evaluations]):
            grid = G.evaluate_recommendation_grid(training,validation,W)
        self.assertEqual(grid['selection']['selected_candidate_id'],'c003')
        self.assertEqual(grid['selection']['tied_candidate_ids'],['c003','c004'])
        self.assertEqual(grid['selection']['selected_by_model']['itemknn'],'c003')

    def test_exact_ties_use_first_in_each_family_without_cold_cohort_selection(self):
        with stubs():
            grid = G.evaluate_recommendation_grid(*toy())
        self.assertEqual(grid['selection']['selected_candidate_id'],'c001')
        self.assertEqual(grid['selection']['selected_by_model'],
                         {'popularity':'c001','itemknn':'c002','mf':'c005','socialmf':'c013'})
        self.assertEqual(len(grid['selection']['tied_candidate_ids']),36)

    def test_small_real_grid_alpha_zero_scores_match_mf_for_each_core(self):
        grid = G.evaluate_recommendation_grid(*toy())
        rows = grid['results']
        mf = {json.dumps(r['params'],sort_keys=True):r for r in rows if r['model']=='mf'}
        for row in rows:
            if row['model']=='socialmf' and row['params']['alpha']==0:
                params = {k:v for k,v in row['params'].items() if k!='alpha'}
                expected = mf[json.dumps(params,sort_keys=True)]
                self.assertEqual(row['score_sha256'],expected['score_sha256'])
                self.assertEqual(row['validation'],expected['validation'])

    def test_invalid_partition_or_graph_fails_before_any_fit(self):
        tr,va,W = toy()
        cases = [(tr,tr,W),(tr,np.zeros_like(va),W),(tr,va,np.zeros((2,2))),
                 (tr,va,np.full((3,3),np.nan)),(tr,va,-np.ones((3,3))),
                 (tr,va,np.ones((3,3),dtype=bool)),(tr[:,:2],va,W)]
        for values in cases:
            with self.subTest(shapes=[v.shape for v in values]), stubs(), \
                    patch.object(StubModel,'fit') as fit, self.assertRaises(ValueError):
                G.evaluate_recommendation_grid(*values)
            fit.assert_not_called()

    def test_invalid_scores_or_failing_fit_invalidates_candidate(self):
        for failure in ('fit','nan','shape'):
            class Broken(StubModel):
                def fit(self, training, *graph):
                    if failure=='fit':
                        raise FloatingPointError('private detail')
                    return self
                def score(self, training):
                    return np.full_like(training,np.nan) if failure=='nan' else np.zeros((1,1))
            with self.subTest(failure=failure), stubs(Broken), self.assertRaises(G.CandidateFailure) as context:
                G.evaluate_recommendation_grid(*toy())
            self.assertEqual(context.exception.candidate_id,'c001')
            self.assertNotIn('private detail',str(context.exception))

    def test_empty_grid_is_not_a_success(self):
        with patch.object(G,'recommendation_candidates',return_value=[]), self.assertRaises(ValueError):
            G.evaluate_recommendation_grid(*toy())


class SplitTests(unittest.TestCase):
    def test_nested_split_retains_historical_holdout_and_conserves_all_pairs(self):
        R = np.array([[1]*10,[1,1,1,0,0,0,0,0,0,0],[0]*10,[1,0,0,0,0,0,0,0,0,0]],dtype=np.float32)
        before = R.copy()
        tr,va,te = G.recommendation_split(R)
        development,historical = _leave_out(R,seed=42)
        np.testing.assert_array_equal(te,historical)
        np.testing.assert_array_equal(tr+va,development)
        np.testing.assert_array_equal(tr+va+te,R)
        self.assertFalse(np.any(tr*va) or np.any(tr*te) or np.any(va*te))
        self.assertEqual((int(tr[0].sum()),int(va[0].sum()),int(te[0].sum())),(7,1,2))
        self.assertEqual((int(tr[1].sum()),int(va[1].sum()),int(te[1].sum())),(1,1,1))
        self.assertEqual((int(tr[3].sum()),int(va[3].sum()),int(te[3].sum())),(1,0,0))
        np.testing.assert_array_equal(R,before)

    def test_split_is_repeatable_does_not_touch_global_rng_and_keeps_binary(self):
        R = np.ones((3,12),dtype=np.float32)
        np.random.seed(17)
        expected = np.random.random(3)
        np.random.seed(17)
        left = G.recommendation_split(R)
        right = G.recommendation_split(R)
        np.testing.assert_array_equal(np.random.random(3),expected)
        for a,b in zip(left,right):
            np.testing.assert_array_equal(a,b)
            self.assertTrue(np.isin(a,[0,1]).all())

    def test_no_historical_argument_or_hidden_holdout_in_selection_core(self):
        # Two experiments can have arbitrary external historical matrices; the
        # core accepts exactly the same training/validation/graph and stays equal.
        import inspect
        self.assertEqual(list(inspect.signature(G.evaluate_recommendation_grid).parameters),
                         ['training','validation','W'])
        with stubs():
            first = G.evaluate_recommendation_grid(*toy())
            second = G.evaluate_recommendation_grid(*toy())
        self.assertEqual(first,second)


class GridReportTests(unittest.TestCase):
    def test_report_reproduces_and_saved_counts_choices_and_hits_are_independently_auditable(self):
        report = G.analyze_recommendation_grid(ROOT/'data')
        self.assertTrue(report['ok'],report)
        self.assertEqual(report,json.loads((ROOT/'reports/recommendation_grid.json').read_text(encoding='utf-8')))
        self.assertEqual(G.recommendation_grid_markdown(report),
                         (ROOT/'reports/recommendation_grid.md').read_text(encoding='utf-8'))
        a = report['analysis']
        self.assertEqual(a['candidate_count'],36)
        self.assertEqual([{k:r[k] for k in ('candidate_id','model','params')} for r in a['results']],G.recommendation_candidates())
        parts = a['split']['partitions']
        self.assertEqual(sum(p['pairs'] for p in parts.values()),5290)
        self.assertEqual(parts['historical_holdout']['pairs'],970)
        self.assertTrue(all(v==0 for v in a['split']['pairwise_overlapping_pairs'].values()))
        tr,va = parts['train']['indices_by_user'],parts['validation']['indices_by_user']
        for row in a['results']:
            ev = row['validation']
            eligible = [i for i,h in enumerate(va) if h]
            hits = ev['user_hits']
            self.assertEqual(len(hits),320)
            self.assertEqual(sum(hits),ev['overall']['hits'])
            self.assertEqual(ev['overall']['eligible_users'],len(eligible))
            self.assertAlmostEqual(ev['overall']['precision_at_k'],sum(hits[i]/10 for i in eligible)/len(eligible))
            self.assertAlmostEqual(ev['overall']['recall_macro'],sum(hits[i]/len(va[i]) for i in eligible)/len(eligible))
            self.assertAlmostEqual(ev['overall']['recall_micro'],sum(hits)/sum(map(len,va)))
            for cohort in ('zero','sparse','warm','cold'):
                selected = [i for i in range(320) if (len(tr[i])==0 if cohort=='zero' else
                            0<len(tr[i])<3 if cohort=='sparse' else len(tr[i])>=3 if cohort=='warm' else len(tr[i])<3)]
                self.assertEqual(ev['cohorts'][cohort]['users'],len(selected))
                self.assertEqual(ev['cohorts'][cohort]['eligible_users'],sum(bool(va[i]) for i in selected))
        # Recompute popularity from ONLY saved training histories, independent of model/evaluator.
        degrees = [sum(j in history for history in tr) for j in range(60)]
        popularity_hits=[]
        for i in range(320):
            top=sorted([j for j in range(60) if j not in tr[i]],key=lambda j:(-degrees[j],j))[:10]
            popularity_hits.append(len(set(top)&set(va[i])))
        self.assertEqual(popularity_hits,a['results'][0]['validation']['user_hits'])
        def rank(row):
            return row['validation']['overall']['precision_at_k'],row['validation']['overall']['recall_macro']
        chosen=max(a['results'],key=rank)
        self.assertEqual(a['selection']['selected_candidate_id'],chosen['candidate_id'])
        self.assertEqual(a['selection']['tied_candidate_ids'],[r['candidate_id'] for r in a['results'] if rank(r)==rank(chosen)])
        for name in ('popularity','itemknn','mf','socialmf'):
            selected=max([r for r in a['results'] if r['model']==name],key=rank)
            self.assertEqual(a['selection']['selected_by_model'][name],selected['candidate_id'])
        # alpha=0 independently fitted controls must match every MF score fingerprint.
        for mf in a['results'][4:12]:
            control=next(r for r in a['results'] if r['model']=='socialmf' and r['params']=={**mf['params'],'alpha':0.})
            self.assertEqual(control['score_sha256'],mf['score_sha256'])
            self.assertEqual(control['validation'],mf['validation'])

    def test_quality_failure_prevents_data_loading_or_search(self):
        with patch.object(G,'check_data',return_value={'ok':False,'status':'fail'}), \
                patch.object(G,'load_all') as load, patch.object(G,'evaluate_recommendation_grid') as search:
            report = G.analyze_recommendation_grid(ROOT/'data')
        load.assert_not_called()
        search.assert_not_called()
        self.assertIsNone(report['analysis'])

    def test_late_candidate_failure_reports_id_without_partial_selection(self):
        calls=[]
        class LateFailure(StubModel):
            def fit(self,training,*graph):
                calls.append(1)
                if len(calls)==35:
                    raise FloatingPointError('private failure detail')
                return self
        with stubs(LateFailure):
            report=G.analyze_recommendation_grid(ROOT/'data')
        self.assertFalse(report['ok'])
        self.assertEqual(report['failed_candidate_id'],'c035')
        self.assertIsNone(report['analysis'])
        self.assertNotIn('private failure detail',json.dumps(report))
        self.assertIn('未完整完成',G.recommendation_grid_markdown(report))

    def test_historical_labels_only_audited_never_passed_to_fitting_scoring_or_metrics(self):
        data=load_all(ROOT/'data')
        R=build_matrix(data['inter'],len(data['users']),len(data['items']))
        training,validation,historical=G.recommendation_split(R)
        owner=self
        events=[]
        class Probe(StubModel):
            def fit(self,matrix,*graph):
                np.testing.assert_array_equal(matrix,training)
                owner.assertFalse(np.any(matrix[historical>0]))
                owner.assertFalse(np.any(matrix[validation>0]))
                events.append('fit')
                return self
            def score(self,matrix):
                np.testing.assert_array_equal(matrix,training)
                events.append('score')
                return np.zeros_like(matrix)
        def evaluate(tr,va,scores,*args,**kwargs):
            np.testing.assert_array_equal(tr,training)
            np.testing.assert_array_equal(va,validation)
            return evaluate_ranking(tr,va,scores,*args,**kwargs)
        with stubs(Probe),patch.object(G,'evaluate_ranking',side_effect=evaluate):
            report=G.analyze_recommendation_grid(ROOT/'data')
        self.assertTrue(report['ok'])
        self.assertEqual(events,['fit','score']*36)

    def test_invalid_nonconserving_split_fails_before_search(self):
        data=load_all(ROOT/'data')
        R=build_matrix(data['inter'],len(data['users']),len(data['items']))
        partitions=G.recommendation_split(R)
        partitions[0][0,0]=1-partitions[0][0,0]
        with patch.object(G,'recommendation_split',return_value=partitions), \
                patch.object(G,'evaluate_recommendation_grid') as search:
            report=G.analyze_recommendation_grid(ROOT/'data')
        self.assertFalse(report['ok'])
        self.assertIsNone(report['analysis'])
        search.assert_not_called()

    def test_markdown_is_identical_after_sorted_json_roundtrip(self):
        with stubs():
            report=G.analyze_recommendation_grid(ROOT/'data')
        rendered=G.recommendation_grid_markdown(report)
        self.assertEqual(rendered,G.recommendation_grid_markdown(json.loads(json.dumps(report,sort_keys=True))))

    def test_cli_preserves_sources_and_old_reports_and_rejects_source_output(self):
        protected=list((ROOT/'data').glob('*.csv'))+[ROOT/'reports'/name for name in (
            'recommend.json','recommend.md','teacher_reference/recommend.json','mf_optimizer.json',
            'social_mf_optimizer.json','recommendation_evaluation.json','classification_grid.json','cluster_grid.json')]
        before=[p.read_bytes() for p in protected]
        with tempfile.TemporaryDirectory() as directory:
            output,markdown=Path(directory)/'grid.json',Path(directory)/'grid.md'
            command=[sys.executable,str(ROOT/'scripts/run_recommendation_grid.py'),'--data-dir',str(ROOT/'data')]
            result=subprocess.run([*command,'--output',str(output),'--markdown-output',str(markdown)],
                                  cwd=directory,capture_output=True,text=True,encoding='utf-8',timeout=150)
            self.assertEqual(result.returncode,0,result.stderr)
            report=json.loads(result.stdout)
            self.assertEqual(report,json.loads(output.read_text(encoding='utf-8')))
            self.assertEqual(markdown.read_text(encoding='utf-8'),G.recommendation_grid_markdown(report))
            for flag in ('--output','--markdown-output'):
                result=subprocess.run([*command,flag,str(ROOT/'data/items.csv')],
                                      cwd=directory,capture_output=True,text=True,encoding='utf-8',timeout=15)
                self.assertEqual(result.returncode,2)
        self.assertEqual(before,[p.read_bytes() for p in protected])


if __name__=='__main__':
    unittest.main()
