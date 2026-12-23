"""Frozen-input auditing, controlled fits, paired arithmetic and safe exports."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ml import recommendation_ablation as A
from ml import recommendation_grid as G
from ml.data import load_all
from ml.ranking import evaluate_ranking
from ml.recommend import MF, SocialMF
from ml.recommendation_snapshot import validate_recommendation_snapshot


ROOT = Path(__file__).resolve().parents[1]


def saved_grid():
    return json.loads(A.FROZEN_INPUT.read_text(encoding='utf-8'))


def toy():
    tr = np.array([[1,0,0,0,0],[0,1,1,0,0],[0,0,0,0,0]], dtype=np.float32)
    va = np.array([[0,1,0,0,0],[0,0,0,1,1],[1,0,0,0,0]], dtype=np.float32)
    W = np.array([[0,.4,0],[.4,0,.2],[0,.2,0]], dtype=np.float32)
    params = dict(k=2,lr=.005,lam=.05,epochs=3,seed=42)
    rows = []
    for name, model, config in (('mf',MF,params),('socialmf',SocialMF,{**params,'alpha':.6})):
        fitted = model(**config).fit(tr, *([W] if name=='socialmf' else []))
        scores = fitted.score(tr)
        ev = evaluate_ranking(tr,va,scores,10)
        rows.append({'candidate_id':name,'model':name,'params':config,**A._frozen_validation(scores,ev)})
    return tr,va,W,rows[1],rows[0]


class SnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_all(ROOT/'data')

    def test_audits_complete_snapshot_without_fitting_or_mutation(self):
        frozen = saved_grid()
        before = deepcopy((frozen,self.data))
        with patch.object(MF,'fit',side_effect=AssertionError('No fit')), \
                patch.object(SocialMF,'fit',side_effect=AssertionError('No fit')), \
                patch.object(G,'evaluate_recommendation_grid',side_effect=AssertionError('No search')):
            a,tr,va,ho,W = validate_recommendation_snapshot(frozen,self.data)
        self.assertEqual((frozen,self.data),before)
        self.assertEqual([int(m.sum()) for m in (tr,va,ho)],[3539,781,970])
        self.assertFalse(np.any(tr*va) or np.any(tr*ho) or np.any(va*ho))
        self.assertEqual(W.shape,(320,320))
        self.assertEqual(a['selection']['selected_by_model']['socialmf'],'c018')
        self.assertEqual(a['selection']['selected_candidate_id'],'c004')

    def test_inconsistent_declarations_hits_and_bindings_fail_before_fit(self):
        changes = [
            (('ok',),1), (('analysis','candidate_count'),35),
            (('analysis','results',0,'params'),{'topk':10}),
            (('analysis','results',0,'candidate_id'),'c002'),
            (('analysis','results',0,'score_sha256'),'bad hash'),
            (('analysis','results',0,'validation','top_indices_sha256'),'g'*64),
            (('analysis','results',0,'validation','user_hits',0),True),
            (('analysis','results',0,'validation','user_hits',0),1.0),
            (('analysis','results',0,'validation','user_hits',0),11),
            (('analysis','results',0,'validation','overall','hits'),999),
            (('analysis','results',0,'validation','cohorts','cold','users'),999),
            (('analysis','results',4,'optimizer'),'other version'),
            (('analysis','selection','selected_by_model','socialmf'),'c013'),
            (('analysis','selection','tied_candidate_ids'),['c001']),
            (('analysis','split','validation_seed'),42),
            (('analysis','split','partitions','train','indices_by_user',0),[]),
            (('analysis','source_content_sha256'),'0'*64),
            (('analysis','implementation_sha256','recommend.py'),'0'*64),
            (('analysis','environment','numpy'),'0'),
            (('analysis','graph','unordered_edges'),0),
            (('analysis','budget','social_alphas'),[0.,.6]),
        ]
        for path,value in changes:
            frozen = saved_grid()
            current = frozen
            for key in path[:-1]:
                current = current[key]
            current[path[-1]] = value
            with self.subTest(path=path,value=value), \
                    patch.object(A,'MF') as mf,patch.object(A,'SocialMF') as social, \
                    patch.object(A,'load_all',return_value=self.data), \
                    patch.object(A.json,'loads',return_value=frozen):
                report = A.analyze_recommendation_ablation(ROOT/'data')
            self.assertFalse(report['ok'],path)
            self.assertIsNone(report['analysis'])
            mf.assert_not_called()
            social.assert_not_called()

    def test_order_missing_rows_and_missing_hit_are_rejected(self):
        for change in ('reverse','missing_candidate','missing_hit'):
            frozen = saved_grid()
            rows = frozen['analysis']['results']
            if change=='reverse':
                rows.reverse()
            elif change=='missing_candidate':
                rows.pop()
            else:
                rows[0]['validation']['user_hits'].pop()
            with self.subTest(change=change),self.assertRaises(ValueError):
                validate_recommendation_snapshot(frozen,self.data)

    def test_changed_source_content_is_rejected(self):
        data = deepcopy(self.data)
        data['social'][0]['weight'] = str(float(data['social'][0]['weight'])+.01)
        with self.assertRaises(ValueError):
            validate_recommendation_snapshot(saved_grid(),data)


class ControlTests(unittest.TestCase):
    def test_variants_change_only_declared_factor_and_do_not_mutate_inputs_or_rng(self):
        tr,va,W,anchor,mf = toy()
        params = anchor['params']
        before = deepcopy(params),W.copy()
        np.random.seed(123)
        expected = np.random.random(4)
        np.random.seed(123)
        variants,p = A.ablation_variants(params,W)
        np.testing.assert_array_equal(np.random.random(4),expected)
        self.assertEqual(p,A.ablation_variants(params,W)[1])
        self.assertEqual(sorted(p),list(range(len(W))))
        self.assertEqual([v[0] for v in variants],
                         ['full','no_social','empty_graph','unit_weights','permuted_users','no_l2'])
        for name,config,graph,change in variants:
            changed = {key for key in params if config[key]!=params[key]}
            self.assertEqual(changed,{'alpha'} if name=='no_social' else {'lam'} if name=='no_l2' else set())
            if name in ('full','no_social','no_l2'):
                np.testing.assert_array_equal(graph,W)
            elif name=='empty_graph':
                self.assertFalse(graph.any())
            elif name=='unit_weights':
                np.testing.assert_array_equal(graph,W>0)
            else:
                np.testing.assert_array_equal(graph,W[np.ix_(p,p)])
                np.testing.assert_array_equal(np.sort(graph.ravel()),np.sort(W.ravel()))
            self.assertFalse(np.shares_memory(graph,W))
        self.assertEqual(params,before[0])
        np.testing.assert_array_equal(W,before[1])

    def test_seven_fits_only_training_history_validation_only_metrics_and_exact_mf_controls(self):
        tr,va,W,anchor,mf = toy()
        originals = [x.copy() for x in (tr,va,W)]
        fits,scores,metrics = [],[],[]
        class MFProbe(MF):
            def fit(self,actual):
                np.testing.assert_array_equal(actual,tr)
                fits.append(('mf',None))
                return super().fit(actual)
            def score(self,actual):
                np.testing.assert_array_equal(actual,tr)
                scores.append('mf')
                return super().score(actual)
        class SocialProbe(SocialMF):
            def fit(self,actual,graph):
                np.testing.assert_array_equal(actual,tr)
                fits.append(('social',graph.copy()))
                return super().fit(actual,graph)
            def score(self,actual):
                np.testing.assert_array_equal(actual,tr)
                scores.append('social')
                return super().score(actual)
        def evaluate(actual,targets,predictions,*args,**kwargs):
            np.testing.assert_array_equal(actual,tr)
            np.testing.assert_array_equal(targets,va)
            metrics.append(1)
            return evaluate_ranking(actual,targets,predictions,*args,**kwargs)
        with patch.object(A,'MF',MFProbe),patch.object(A,'SocialMF',SocialProbe), \
                patch.object(A,'evaluate_ranking',side_effect=evaluate), \
                patch.object(G,'evaluate_recommendation_grid',side_effect=AssertionError('No search')):
            result = A.evaluate_ablation(tr,va,W,anchor,mf)
        self.assertEqual(scores,['mf']+['social']*6)
        self.assertEqual(len(metrics),7)
        self.assertEqual([name for name,_ in fits],['mf']+['social']*6)
        for (_,actual),(_,_,expected,_) in zip(fits[1:],A.ablation_variants(anchor['params'],W)[0]):
            np.testing.assert_array_equal(actual,expected)
        for run in result['runs'][1:3]:
            self.assertEqual(run['factors_sha256'],result['matched_mf_audit']['factors_sha256'])
            self.assertEqual(run['score_sha256'],mf['score_sha256'])
        for value,before in zip((tr,va,W),originals):
            np.testing.assert_array_equal(value,before)

    def test_wrong_matched_core_fails_before_fitting(self):
        tr,va,W,anchor,mf = toy()
        mf['params']['k'] += 1
        with patch.object(A,'MF') as fit,self.assertRaises(ValueError):
            A.evaluate_ablation(tr,va,W,anchor,mf)
        fit.assert_not_called()

    def test_valid_syntax_but_wrong_mf_score_digest_stops_before_social_fits(self):
        tr,va,W,anchor,mf = toy()
        mf['score_sha256'] = '0'*64
        with patch.object(A,'SocialMF') as fit,self.assertRaises(ValueError):
            A.evaluate_ablation(tr,va,W,anchor,mf)
        fit.assert_not_called()

    def test_wrong_anchor_score_or_top_digest_stops_before_any_control(self):
        for kind in ('scores','ranking'):
            tr,va,W,anchor,mf = toy()
            if kind=='scores':
                anchor['score_sha256'] = '0'*64
            else:
                anchor['validation']['top_indices_sha256'] = '0'*64
            with self.subTest(kind=kind),patch.object(A,'SocialMF',wraps=SocialMF) as fit, \
                    self.assertRaises(A.AblationFailure) as error:
                A.evaluate_ablation(tr,va,W,anchor,mf)
            self.assertEqual(error.exception.run_id,'full')
            self.assertEqual(fit.call_count,1)

    def test_late_run_failure_names_run_and_does_not_return_partial_analysis(self):
        class Broken(SocialMF):
            def fit(self,training,W):
                if self.lam==0:
                    raise FloatingPointError('private failure detail')
                return super().fit(training,W)
        with patch.object(A,'SocialMF',Broken):
            report = A.analyze_recommendation_ablation(ROOT/'data')
        self.assertFalse(report['ok'])
        self.assertEqual(report['failed_run_id'],'no_l2')
        self.assertIsNone(report['analysis'])
        self.assertNotIn('private failure detail',json.dumps(report))
        self.assertIn('未完整完成',A.recommendation_ablation_markdown(report))

    def test_exact_factor_guard_is_enforced(self):
        tr,va,W,anchor,mf = toy()
        class Broken(SocialMF):
            def fit(self,training,graph):
                super().fit(training,graph)
                if self.alpha==0:
                    self.P_[0,0] += .01
                return self
        with patch.object(A,'SocialMF',Broken),self.assertRaises(A.AblationFailure) as error:
            A.evaluate_ablation(tr,va,W,anchor,mf)
        self.assertEqual(error.exception.run_id,'no_social')


class PairedTests(unittest.TestCase):
    def setUp(self):
        tr = np.array([[0,0,0,0],[1,0,0,0],[1,1,1,0],[1,0,0,0]],dtype=np.float32)
        va = np.array([[1,1,0,0],[0,1,1,0],[0,0,0,1],[0,0,0,0]],dtype=np.float32)
        self.base = evaluate_ranking(tr,va,np.array([[4,1,3,2],[0,4,1,3],[0,0,0,1],[0,0,0,0]]),2)
        self.variant = evaluate_ranking(tr,va,np.array([[4,3,2,1],[0,1,2,3],[0,0,0,1],[0,0,0,0]]),2)

    def test_hand_calculated_deltas_cohorts_and_denominators(self):
        pair = A.paired_differences(self.base,self.variant)
        s = pair['overall']
        self.assertEqual([r['delta_hits'] for r in pair['users']],[1,0,0,0])
        self.assertEqual((s['eligible_users'],s['higher_hits_users'],s['equal_hits_users'],s['lower_hits_users']),
                         (3,1,2,0))
        self.assertEqual(s['net_hits'],1)
        self.assertAlmostEqual(s['delta_precision_at_k'],1/6)
        self.assertAlmostEqual(s['delta_recall_macro'],1/6)
        self.assertAlmostEqual(s['delta_recall_micro'],1/5)
        self.assertEqual(pair['cohorts']['cold']['users'],3)
        self.assertEqual(pair['cohorts']['cold']['eligible_users'],2)
        self.assertEqual(pair['cohorts']['warm']['net_hits'],0)
        reverse = A.paired_differences(self.variant,self.base)['overall']
        self.assertEqual(reverse['lower_hits_users'],1)
        self.assertAlmostEqual(reverse['delta_precision_at_k'],-1/6)

    def test_empty_eligible_cohorts_use_none_not_zero(self):
        for ev in (self.base,self.variant):
            for r in ev['users']:
                r.update(eligible=False,heldout_positives=0,hits=0)
        pair = A.paired_differences(self.base,self.variant)
        for s in [pair['overall'],*pair['cohorts'].values()]:
            self.assertEqual(s['eligible_users'],0)
            self.assertIsNone(s['delta_precision_at_k'])
            self.assertIsNone(s['delta_recall_macro'])
            self.assertIsNone(s['delta_recall_micro'])

    def test_paired_alignment_and_invalid_hits_are_rejected(self):
        changes = [('user_index',9),('training_interactions',9),('heldout_positives',9),
                   ('candidate_count',9),('eligible',False),('hits',True),('hits',-1),('hits',3)]
        for key,value in changes:
            variant = deepcopy(self.variant)
            variant['users'][0][key] = value
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):
                A.paired_differences(self.base,variant)
        variant = deepcopy(self.variant)
        variant['users'].pop()
        with self.assertRaises(ValueError):
            A.paired_differences(self.base,variant)
        variant = deepcopy(self.variant)
        variant['k'] += 1
        with self.assertRaises(ValueError):
            A.paired_differences(self.base,variant)


class ReportTests(unittest.TestCase):
    def test_report_reproduces_with_independent_top_hits_and_paired_audit(self):
        report = A.analyze_recommendation_ablation(ROOT/'data')
        self.assertTrue(report['ok'],report)
        self.assertEqual(report,json.loads((ROOT/'reports/recommendation_ablation.json').read_text(encoding='utf-8')))
        self.assertEqual(A.recommendation_ablation_markdown(report),
                         (ROOT/'reports/recommendation_ablation.md').read_text(encoding='utf-8'))
        a = report['analysis']
        self.assertEqual(a['anchor']['candidate_id'],'c018')
        self.assertEqual(a['matched_mf_audit']['candidate_id'],'c006')
        self.assertFalse(a['protocol_rules']['historical_holdout_evaluated'])
        self.assertFalse(a['protocol_rules']['reselection'])
        tr = a['split']['partitions']['train']['indices_by_user']
        va = a['split']['partitions']['validation']['indices_by_user']
        ho = a['split']['partitions']['historical_holdout']['indices_by_user']
        for run in a['runs']:
            ev = run['evaluation']
            independent_hits = []
            for i,user in enumerate(ev['users']):
                top = user['top_indices']
                self.assertEqual(len(top),len(set(top)))
                self.assertFalse(set(top)&set(tr[i]))
                self.assertEqual(len(top),min(10,60-len(tr[i])))
                independent_hits.append(len(set(top)&set(va[i])))
                self.assertEqual(user['hits'],independent_hits[-1])
                self.assertFalse(set(tr[i])&set(ho[i]))
            s = ev['overall']
            self.assertEqual(s['hits'],sum(independent_hits))
            self.assertEqual(s['eligible_users'],310)
            self.assertAlmostEqual(s['precision_at_k'],sum(independent_hits)/3100)
            self.assertAlmostEqual(s['recall_macro'],sum(h/len(v) for h,v in zip(independent_hits,va) if v)/310)
        base = a['runs'][0]['evaluation']
        for run,pair in zip(a['runs'][1:],a['paired_differences']):
            ev = run['evaluation']
            deltas = [right['hits']-left['hits'] for left,right in zip(base['users'],ev['users']) if left['eligible']]
            s = pair['overall']
            self.assertEqual(s['net_hits'],sum(deltas))
            self.assertEqual([s['higher_hits_users'],s['equal_hits_users'],s['lower_hits_users']],
                             [sum(d>0 for d in deltas),sum(d==0 for d in deltas),sum(d<0 for d in deltas)])
            self.assertAlmostEqual(s['delta_precision_at_k'],ev['overall']['precision_at_k']-base['overall']['precision_at_k'])
            self.assertAlmostEqual(s['delta_recall_macro'],ev['overall']['recall_macro']-base['overall']['recall_macro'])
            self.assertIsNone(pair['cohorts']['zero']['delta_precision_at_k'])
        permutation = a['graph_permutation']['mapping_new_user_to_original_graph_user']
        self.assertEqual(sorted(permutation),list(range(320)))

    def test_quality_failure_prevents_loading_and_fitting(self):
        with patch.object(A,'check_data',return_value={'ok':False,'status':'fail'}), \
                patch.object(A,'load_all') as load,patch.object(A,'evaluate_ablation') as fit:
            report = A.analyze_recommendation_ablation(ROOT/'data')
        load.assert_not_called()
        fit.assert_not_called()
        self.assertIsNone(report['analysis'])

    def test_unreadable_frozen_input_returns_failure_without_fits(self):
        with patch.object(A.Path,'read_text',side_effect=OSError('private path')), \
                patch.object(A,'evaluate_ablation') as fit:
            report = A.analyze_recommendation_ablation(ROOT/'data')
        fit.assert_not_called()
        self.assertFalse(report['ok'])
        self.assertIsNone(report['analysis'])
        self.assertNotIn('private path',json.dumps(report))

    def test_markdown_stable_after_sorted_roundtrip_and_limitations_visible(self):
        report = json.loads((ROOT/'reports/recommendation_ablation.json').read_text(encoding='utf-8'))
        rendered = A.recommendation_ablation_markdown(report)
        self.assertEqual(rendered,A.recommendation_ablation_markdown(json.loads(json.dumps(report,sort_keys=True))))
        for text in ('情境特征尚未接入','存在选择偏差','不是置换检验','不保持每个具体用户的度数','独立新数据'):
            self.assertIn(text,rendered)

    def test_cli_exports_from_external_cwd_and_preserves_all_existing_inputs(self):
        protected = list((ROOT/'data').glob('*.csv')) + [p for p in (ROOT/'reports').rglob('*')
                     if p.is_file() and p.name not in ('recommendation_ablation.json','recommendation_ablation.md')]
        before = [p.read_bytes() for p in protected]
        with tempfile.TemporaryDirectory() as directory:
            output,markdown = Path(directory)/'ablation.json',Path(directory)/'ablation.md'
            result = subprocess.run([sys.executable,str(ROOT/'scripts/analyze_recommendation_ablation.py'),
                                     '--data-dir',str(ROOT/'data'),'--output',str(output),'--markdown-output',str(markdown)],
                                    cwd=directory,capture_output=True,text=True,encoding='utf-8',timeout=90)
            self.assertEqual(result.returncode,0,result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report,json.loads(output.read_text(encoding='utf-8')))
            self.assertEqual(markdown.read_text(encoding='utf-8'),A.recommendation_ablation_markdown(report))
        self.assertEqual(before,[p.read_bytes() for p in protected])

    def test_both_cli_outputs_protect_csv_frozen_input_and_hardlinks(self):
        before = A.FROZEN_INPUT.read_bytes()
        source = ROOT/'data/items.csv'
        source_before = source.read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            frozen_alias,source_alias = Path(directory)/'frozen.json',Path(directory)/'source.json'
            os.link(A.FROZEN_INPUT,frozen_alias)
            os.link(source,source_alias)
            command = [sys.executable,str(ROOT/'scripts/analyze_recommendation_ablation.py'),'--data-dir',str(ROOT/'data')]
            for flag in ('--output','--markdown-output'):
                for target in (source,source_alias,A.FROZEN_INPUT,frozen_alias):
                    result = subprocess.run([*command,flag,str(target)],cwd=directory,
                                            capture_output=True,text=True,encoding='utf-8',timeout=15)
                    with self.subTest(flag=flag,target=target):
                        self.assertEqual(result.returncode,2,result.stderr)
        self.assertEqual(A.FROZEN_INPUT.read_bytes(),before)
        self.assertEqual(source.read_bytes(),source_before)


if __name__=='__main__':
    unittest.main()
