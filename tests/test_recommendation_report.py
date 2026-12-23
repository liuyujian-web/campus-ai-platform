"""Read-only fixed comparisons, training isolation and cold split audits."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ml import recommendation_report as RR
from ml import recommend as RC
from ml.data import build_matrix, load_all
from ml.train import _leave_out


ROOT = Path(__file__).resolve().parents[1]


class ScenarioTests(unittest.TestCase):
    def test_existing_split_preserved_and_selected_rows_only_moved_to_holdout(self):
        R = np.array([[1,1,0], [0,1,0], [1,0,1], [0,0,0]], dtype=np.float32)
        original = R.copy()
        with patch.object(RR,'COLD_USERS',1):
            scenarios = RR.evaluation_scenarios(R)
        training, heldout = _leave_out(R)
        np.testing.assert_array_equal(scenarios[0][1],training)
        np.testing.assert_array_equal(scenarios[0][2],heldout)
        _, ztr, zte, selected = scenarios[1]
        self.assertEqual(len(selected),1)
        for i in range(len(R)):
            np.testing.assert_array_equal(ztr[i], np.zeros(3) if i in selected else training[i])
            np.testing.assert_array_equal(zte[i], R[i] if i in selected else heldout[i])
        np.testing.assert_array_equal(ztr+zte,R)
        self.assertFalse(np.any(ztr*zte))
        np.testing.assert_array_equal(R,original)

    def test_cohort_selection_uses_only_training_not_heldout_or_global_rng(self):
        training = np.eye(6, dtype=np.float32)
        np.random.seed(12)
        expected = np.random.random(3)
        np.random.seed(12)
        with patch.object(RR,'_leave_out',return_value=(training,np.zeros((6,6)))), patch.object(RR,'COLD_USERS',2):
            left = RR.evaluation_scenarios(np.eye(6))[1][3]
        with patch.object(RR,'_leave_out',return_value=(training,1-training)), patch.object(RR,'COLD_USERS',2):
            right = RR.evaluation_scenarios(np.ones((6,6)))[1][3]
        self.assertEqual(left,right)
        np.testing.assert_array_equal(np.random.random(3),expected)

    def test_no_available_users_and_small_cohort_do_not_invent_users(self):
        self.assertEqual(RR.evaluation_scenarios(np.zeros((2,2)))[1][3],[])
        self.assertEqual(RR.evaluation_scenarios(np.eye(2))[1][3],[0,1])


class RecommendationReportTests(unittest.TestCase):
    def test_snapshot_reproduces_and_per_user_rankings_independently_reconcile(self):
        report = RR.analyze_recommendations(ROOT/'data')
        self.assertTrue(report['ok'], report)
        self.assertEqual(report,json.loads((ROOT/'reports/recommendation_evaluation.json').read_text(encoding='utf-8')))
        self.assertEqual(RR.recommendation_markdown(report),
                         (ROOT/'reports/recommendation_evaluation.md').read_text(encoding='utf-8'))
        a = report['analysis']
        for scenario in a['scenarios']:
            tr,te = scenario['training_indices_by_user'],scenario['heldout_indices_by_user']
            self.assertEqual(sum(map(len,tr)),scenario['training_pairs'])
            self.assertEqual(sum(map(len,te)),scenario['heldout_pairs'])
            self.assertEqual(scenario['training_pairs']+scenario['heldout_pairs'],5290)
            self.assertTrue(all(not set(t)&set(h) for t,h in zip(tr,te)))
            for run in scenario['runs']:
                ev = run['evaluation']
                eligible = []
                for i,row in enumerate(ev['users']):
                    top = row['top_indices']
                    self.assertFalse(set(top)&set(tr[i]))
                    self.assertEqual(len(top),min(10,60-len(tr[i])))
                    self.assertEqual(len(top),len(set(top)))
                    hits = len(set(top)&set(te[i]))
                    self.assertEqual(row['hits'],hits)
                    self.assertEqual(row['eligible'],bool(te[i]))
                    if te[i]:
                        eligible.append((i,hits))
                self.assertEqual(ev['overall']['hits'],sum(h for i,h in eligible))
                self.assertAlmostEqual(ev['overall']['precision_at_k'],sum(h/10 for i,h in eligible)/len(eligible))
                for name in ('zero','sparse','warm','cold'):
                    ids = [i for i in range(320) if ((len(tr[i])==0) if name=='zero' else
                           (0<len(tr[i])<3) if name=='sparse' else (len(tr[i])>=3) if name=='warm' else (len(tr[i])<3))]
                    self.assertEqual(ev['cohorts'][name]['users'],len(ids))
                    self.assertEqual(ev['cohorts'][name]['eligible_users'],sum(bool(te[i]) for i in ids))
            # Independently recompute popularity ranking from training only.
            degrees = [sum(j in history for history in tr) for j in range(60)]
            self.assertEqual(degrees,scenario['training_item_degrees'])
            for i,row in enumerate(scenario['runs'][0]['evaluation']['users']):
                expected = sorted([j for j in range(60) if j not in tr[i]],key=lambda j:(-degrees[j],j))[:10]
                self.assertEqual(row['top_indices'],expected)
        self.assertEqual(a['scenarios'][0]['runs'][0]['evaluation']['cohorts']['zero']['eligible_users'],0)
        self.assertEqual(a['scenarios'][1]['runs'][0]['evaluation']['cohorts']['zero']['eligible_users'],20)

    def test_all_models_fit_and_score_only_their_scenario_training_matrix(self):
        data = load_all(ROOT/'data')
        R = build_matrix(data['inter'],len(data['users']),len(data['items']))
        expected = RR.evaluation_scenarios(R)
        seen = []
        class Probe:
            def __init__(self,name,scenario):
                self.name,self.scenario = name,scenario
            def fit(self,matrix,*graph):
                np.testing.assert_array_equal(matrix,expected[self.scenario][1])
                if graph:
                    self.assert_graph(graph[0])
                seen.append(('fit',self.scenario,self.name,matrix.copy()))
            def assert_graph(self,graph):
                self_graph = np.zeros((320,320),dtype=np.float32)
                for row in data['social']:
                    i,j = int(row['src'][1:])-1,int(row['dst'][1:])-1
                    self_graph[i,j] = self_graph[j,i] = float(row['weight'])
                np.testing.assert_array_equal(graph,self_graph)
            def score(self,matrix):
                np.testing.assert_array_equal(matrix,expected[self.scenario][1])
                seen.append(('score',self.scenario,self.name,matrix.copy()))
                return np.zeros_like(matrix)
        calls = []
        def models():
            index = len(calls)
            calls.append(index)
            return [(name,Probe(name,index),{}) for name in ('popularity','itemknn','mf','socialmf')]
        with patch.object(RR,'_models',side_effect=models):
            report = RR.analyze_recommendations(ROOT/'data')
        self.assertTrue(report['ok'])
        self.assertEqual(calls,[0,1])
        self.assertEqual([(kind,i,name) for kind,i,name,_ in seen],
                         [(kind,i,name) for i in (0,1) for name in ('popularity','itemknn','mf','socialmf') for kind in ('fit','score')])

    def test_quality_and_late_model_failure_do_not_publish_partial_scores(self):
        with patch.object(RR,'check_data',return_value={'ok':False,'status':'fail'}), patch.object(RR,'load_all') as load:
            report = RR.analyze_recommendations(ROOT/'data')
        load.assert_not_called()
        self.assertIsNone(report['analysis'])
        with patch.object(RC.SocialMF,'fit',side_effect=FloatingPointError):
            report = RR.analyze_recommendations(ROOT/'data')
        self.assertFalse(report['ok'])
        self.assertIsNone(report['analysis'])
        self.assertIn('未完整完成',RR.recommendation_markdown(report))

    def test_cli_preserves_data_and_historical_reports_and_rejects_source_outputs(self):
        protected = list((ROOT/'data').glob('*.csv'))+[ROOT/'reports'/name for name in (
            'recommend.json','recommend.md','teacher_reference/recommend.json','mf_optimizer.json',
            'social_mf_optimizer.json','classification_grid.json','cluster_grid.json')]
        before = [p.read_bytes() for p in protected]
        with tempfile.TemporaryDirectory() as directory:
            output,markdown = Path(directory)/'evaluation.json',Path(directory)/'evaluation.md'
            command = [sys.executable,str(ROOT/'scripts/evaluate_recommendations.py'),'--data-dir',str(ROOT/'data')]
            result = subprocess.run([*command,'--output',str(output),'--markdown-output',str(markdown)],
                                    cwd=directory,capture_output=True,text=True,encoding='utf-8',timeout=45)
            self.assertEqual(result.returncode,0,result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report,json.loads(output.read_text(encoding='utf-8')))
            self.assertEqual(markdown.read_text(encoding='utf-8'),RR.recommendation_markdown(report))
            for flag in ('--output','--markdown-output'):
                result = subprocess.run([*command,flag,str(ROOT/'data/interactions.csv')],
                                        cwd=directory,capture_output=True,text=True,encoding='utf-8',timeout=15)
                self.assertEqual(result.returncode,2)
        self.assertEqual(before,[p.read_bytes() for p in protected])


if __name__ == '__main__':
    unittest.main()
