"""Hand-built references are test fixtures, not actual independent human work."""
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from ml.annotation import FIELDS, prepare_batch
from ml.moderation_evaluation import (prepare_reference,validate_reference,classification_metrics,
    evaluate_results,run_evaluation,evaluation_markdown,EvaluationError)
from ml.moderation_contract import ModerationUnavailableError,ModerationContractError


ROOT = Path(__file__).resolve().parents[1]


class EvaluationFixtures(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root/'source/texts.csv'
        self.source.parent.mkdir()
        self.write_csv(self.source,('text_id','text','label','label_source'),[
            {'text_id':f't{i:04d}','text':f'合成评估正文{i}，包含手机号','label':'ad','label_source':'synthetic-test'}
            for i in range(8)])
        self.batch = self.root/'batch'
        prepare_batch(self.source,self.batch,size=8)
        self.a,self.b = self.batch/'annotator_a.csv',self.batch/'annotator_b.csv'
        self.manifest = self.batch/'manifest.json'
        self.adjudication = self.root/'adjudication.csv'

    @staticmethod
    def write_csv(path,fields,rows):
        with path.open('w',encoding='utf-8-sig',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def read_csv(path):
        with path.open(encoding='utf-8-sig',newline='') as stream:
            return list(csv.DictReader(stream))

    def fill(self,a,b):
        for path,labels in ((self.a,a),(self.b,b)):
            rows = self.read_csv(path)
            for row,label in zip(rows,labels):
                row['label']=label
            self.write_csv(path,FIELDS,rows)

    def prepare(self,**kwargs):
        return prepare_reference(self.source,self.manifest,self.a,self.b,'fixture-a','fixture-b',**kwargs)

    def ready(self,labels=None):
        labels = ['privacy']*8 if labels is None else labels
        self.fill(labels,labels)
        return self.prepare()['dataset']

    def cli(self,*args):
        return subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_moderation.py'),*map(str,args)],
            cwd=self.root,env={**os.environ,'PYTHONUTF8':'1'},capture_output=True,text=True,encoding='utf-8',timeout=15)

    def prepare_args(self):
        return ['prepare','--texts',self.source,'--manifest',self.manifest,'--a',self.a,'--b',self.b,
                '--annotator-a','fixture-a','--annotator-b','fixture-b']


class ReferenceTests(EvaluationFixtures):
    def test_blank_and_partial_annotations_have_no_dataset_or_metrics(self):
        for labels in (['']*8,['normal']*7+['']):
            self.fill(labels,['normal']*8)
            result = self.prepare()
            self.assertEqual(result['status'],'needs_annotations')
            self.assertIsNone(result['dataset'])
            self.assertIsNone(result['metrics'])

    def test_consensus_uses_declared_annotations_never_stored_labels(self):
        dataset = self.ready()
        self.assertEqual({s['reference_label'] for s in dataset['samples']},{'privacy'})
        self.assertNotIn('label_source',json.dumps(dataset))
        self.assertEqual(dataset['adjudicated_count'],0)
        self.assertIsNone(dataset['adjudication_sha256'])
        validate_reference(dataset)
        self.assertEqual(dataset,self.prepare()['dataset'])

    def test_disagreement_blocks_until_every_disagreement_is_adjudicated(self):
        self.fill(['normal']*8,['normal']*6+['ad','privacy'])
        result = self.prepare()
        self.assertEqual((result['status'],result['disagreements'],result['unresolved']),('needs_adjudication',2,2))
        self.assertIsNone(result['dataset'])
        rows = self.read_csv(self.a)
        for row in rows:
            row['label']=''
        rows[-1]['label']='abuse'
        self.write_csv(self.adjudication,FIELDS,rows)
        result = self.prepare(adjudication_path=self.adjudication,adjudicator='fixture-adjudicator')
        self.assertEqual(result['unresolved'],1)
        rows[-2]['label']='privacy'
        self.write_csv(self.adjudication,FIELDS,rows)
        result = self.prepare(adjudication_path=self.adjudication,adjudicator='fixture-adjudicator')
        self.assertEqual(result['status'],'ready')
        self.assertEqual([s['reference_label'] for s in result['dataset']['samples']],['normal']*6+['privacy','abuse'])
        self.assertEqual(result['dataset']['adjudicated_count'],2)
        self.assertEqual(result['dataset']['adjudication_sha256'],hashlib.sha256(self.adjudication.read_bytes()).hexdigest())

    def test_adjudication_cannot_replace_agreements_or_reuse_rater_file(self):
        self.ready()
        rows = self.read_csv(self.a)
        self.write_csv(self.adjudication,FIELDS,rows)
        with self.assertRaises(EvaluationError):
            self.prepare(adjudication_path=self.adjudication,adjudicator='fixture')
        with self.assertRaises(EvaluationError):
            self.prepare(adjudication_path=self.a,adjudicator='fixture')
        with self.assertRaises(EvaluationError):
            self.prepare(adjudication_path=self.adjudication,adjudicator=' ')

    def test_source_manifest_task_or_rater_identity_tampering_is_rejected(self):
        self.ready()
        with self.assertRaises(ValueError):
            prepare_reference(self.source,self.manifest,self.a,self.b,'same','SAME')
        rows = self.read_csv(self.b)
        rows[0]['text']='偷偷替换正文'
        self.write_csv(self.b,FIELDS,rows)
        with self.assertRaises(ValueError):
            self.prepare()

    def test_complete_reference_inputs_cannot_change_between_agreement_and_export(self):
        self.ready()
        from ml.annotation import evaluate_batch
        agreement = evaluate_batch(self.source,self.manifest,self.a,self.b,'fixture-a','fixture-b')
        rows = self.read_csv(self.a)
        rows[0]['label']='normal'
        self.write_csv(self.a,FIELDS,rows)
        with patch('ml.moderation_evaluation.evaluate_batch',return_value=agreement), \
                self.assertRaises(EvaluationError):
            self.prepare()

    def test_dataset_rejects_bad_fingerprint_missing_fields_duplicate_text_and_invalid_labels(self):
        dataset = self.ready()
        changes = []
        for key,value in (('label_basis','synthetic'),('dataset_sha256','0'*64),('adjudicated_count',True)):
            changes.append({**dataset,key:value})
        for key,value in (('text','换了正文'),('reference_label','unknown'),('sample_id','sample_bad')):
            changed = deepcopy(dataset)
            changed['samples'][0][key]=value
            changes.append(changed)
        changed = deepcopy(dataset)
        changed['samples'][1]['text']=changed['samples'][0]['text']
        changed['samples'][1]['text_sha256']=changed['samples'][0]['text_sha256']
        changes.append(changed)
        changes.append({key:value for key,value in dataset.items() if key!='annotation_sha256'})
        for changed in changes:
            with self.subTest(change=changed.get('label_basis')),self.assertRaises(ValueError):
                validate_reference(changed)


class MetricTests(EvaluationFixtures):
    def test_hand_calculated_all_and_conditional_metrics_and_binary_denominators(self):
        labels = ['normal','normal','ad','ad','abuse','abuse','privacy','privacy']
        dataset = self.ready(labels)
        backend = Mock(backend='local',model='fixture-model')
        backend.moderate.side_effect=[
            {'label':'normal','confidence':.6,'evidence':''},
            {'label':'ad','confidence':.6,'evidence':'合成'},
            {'label':'ad','confidence':.6,'evidence':'合成'},
            ModerationContractError('invalid_json'),
            {'label':'abuse','confidence':.6,'evidence':'合成'},
            {'label':'normal','confidence':.6,'evidence':''},
            {'label':'privacy','confidence':.6,'evidence':'手机号'},
            ModerationUnavailableError('backend_unavailable')]
        report = run_evaluation(dataset,client=backend,allow_remote=True,timeout=2,model_revision='fixture-revision')
        metrics = report['metrics']
        self.assertEqual((metrics['total'],metrics['completed'],metrics['failed']),(8,6,2))
        self.assertEqual(metrics['all_cases']['confusion_matrix'],[
            [1,1,0,0,0],[0,1,0,0,1],[1,0,1,0,0],[0,0,0,1,1]])
        self.assertEqual(metrics['all_cases']['accuracy'],.5)
        self.assertAlmostEqual(metrics['all_cases']['macro_f1'],7/12)
        self.assertAlmostEqual(metrics['completed_cases']['accuracy'],4/6)
        self.assertAlmostEqual(metrics['completed_cases']['macro_f1'],17/24)
        binary = metrics['binary_reference']
        self.assertEqual((binary['false_allow'],binary['false_block'],binary['unresolved_violating']),(1,1,2))
        self.assertEqual(binary['false_allow_over_all_violating'],1/6)
        self.assertEqual(binary['false_block_over_all_normal'],1/2)
        self.assertEqual(report['status'],'complete_with_failures')
        self.assertEqual(backend.moderate.call_count,8)
        self.assertFalse(report['revision_verified'])
        self.assertEqual(report['model_id_sha256'],hashlib.sha256(b'fixture-model').hexdigest())
        self.assertNotIn('fixture-model',json.dumps(report))
        self.assertIn('no_valid_result',evaluation_markdown(report))
        for call,sample in zip(backend.moderate.call_args_list,dataset['samples']):
            self.assertEqual(call.args,(sample['text'],))
            self.assertEqual(call.kwargs,{'timeout':2})

    def test_all_failures_have_null_conditional_scores_and_no_false_allow(self):
        dataset = self.ready()
        backend = Mock(backend='local')
        backend.moderate.side_effect=RuntimeError('private-exception')
        report = run_evaluation(dataset,client=backend,allow_remote=True)
        metrics = report['metrics']
        self.assertEqual(metrics['failed'],8)
        self.assertEqual(metrics['outcomes']['runner_error'],8)
        self.assertIsNone(metrics['completed_cases']['accuracy'])
        self.assertIsNone(metrics['completed_cases']['macro_f1'])
        self.assertEqual(metrics['all_cases']['accuracy'],0)
        self.assertEqual(metrics['binary_reference']['false_allow'],0)
        self.assertEqual(metrics['binary_reference']['unresolved_violating'],8)
        self.assertIsNone(metrics['binary_reference']['false_block_over_all_normal'])
        self.assertNotIn('private-exception',json.dumps(report))

    def test_four_fixed_labels_and_zero_division_policy_are_explicit(self):
        result = classification_metrics(['normal'],['normal'])
        self.assertEqual(result['accuracy'],1)
        self.assertEqual(result['macro_f1'],.25)
        self.assertEqual(result['per_class']['ad']['f1'],0)
        self.assertEqual(result['zero_division'],0)
        for a,b in ((['normal'],[]),(['bad'],['normal']),(['normal'],['bad']),(['normal'],[True])):
            with self.assertRaises(EvaluationError):
                classification_metrics(a,b)

    def test_results_cannot_drop_reorder_or_relabel_samples_or_count_failure_as_prediction(self):
        dataset = self.ready()
        report = run_evaluation(dataset)
        rows = report['results']
        changes = [rows[:-1],list(reversed(rows))]
        for key,value in (('case_id','unknown'),('expected_label','normal'),('predicted_label',None),
                          ('status','mismatched'),('status','unavailable')):
            changed = deepcopy(rows)
            changed[0][key]=value
            changes.append(changed)
        for changed in changes:
            with self.assertRaises(EvaluationError):
                evaluate_results(dataset,changed)

    def test_reference_validation_and_remote_opt_in_happen_before_any_calls(self):
        dataset = self.ready()
        backend = Mock(backend='local')
        with self.assertRaises(ValueError):
            run_evaluation(dataset,client=backend)
        dataset['samples'][0]['text']='换了正文'
        with self.assertRaises(ValueError):
            run_evaluation(dataset,client=backend,allow_remote=True)
        backend.moderate.assert_not_called()

    def test_invalid_revision_is_rejected_before_calls_and_bad_model_metadata_keeps_failure_counts(self):
        dataset = self.ready()
        backend = Mock(backend='local')
        for revision in ('',True,'\ud800','x'*257):
            with self.subTest(revision_type=type(revision).__name__),self.assertRaises(EvaluationError):
                run_evaluation(dataset,client=backend,allow_remote=True,model_revision=revision)
        backend.moderate.assert_not_called()
        from ml.llm_client import LLMClient
        client = LLMClient(backend='local',model='\ud800',base_url='http://test.invalid/v1')
        with patch('ml.llm_client._post_json') as post:
            report = run_evaluation(dataset,client=client,allow_remote=True)
        self.assertEqual(report['metrics']['outcomes']['unavailable'],8)
        self.assertIsNone(report['model_id_sha256'])
        post.assert_not_called()

    def test_runner_does_not_mutate_dataset_or_inherit_remote_environment_by_default(self):
        dataset = self.ready()
        before = deepcopy(dataset)
        with patch.dict(os.environ,{'LLM_BACKEND':'local','LLM_MODERATION_FALLBACK':'mock'}), \
                patch('ml.llm_client._post_json',side_effect=AssertionError('No network')):
            report = run_evaluation(dataset)
        self.assertEqual(report['mode'],'offline_mock')
        self.assertEqual(report['policy']['max_attempts'],1)
        self.assertEqual(report['policy']['fallback'],'error')
        self.assertEqual(report['metrics']['all_cases']['accuracy'],1)
        self.assertIsNone(report['model_id_sha256'])
        self.assertEqual(dataset,before)

    def test_evaluation_is_reproducible_and_markdown_stable_after_sorted_roundtrip(self):
        dataset = self.ready()
        first = run_evaluation(dataset)
        self.assertEqual(first,run_evaluation(dataset))
        self.assertEqual(evaluation_markdown(first),evaluation_markdown(json.loads(json.dumps(first,sort_keys=True))))


class CliTests(EvaluationFixtures):
    def test_prepare_pending_and_ready_exports_never_generate_fake_metrics(self):
        pending = self.root/'pending'
        result = self.cli(*self.prepare_args(),'--output-dir',pending)
        self.assertEqual(result.returncode,3,result.stderr)
        self.assertIsNone(json.loads(result.stdout)['metrics'])
        self.assertFalse((pending/'dataset.json').exists())
        self.ready()
        ready = self.root/'ready'
        result = self.cli(*self.prepare_args(),'--output-dir',ready)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIsNone(json.loads(result.stdout)['metrics'])
        self.assertTrue((ready/'dataset.json').exists())

    def test_run_export_preserves_inputs_no_remote_by_environment_and_no_score_threshold_exit(self):
        dataset = self.ready(['normal']*8)
        dataset_path = self.root/'reference/dataset.json'
        dataset_path.parent.mkdir()
        dataset_path.write_text(json.dumps(dataset),encoding='utf-8')
        target = self.root/'result'
        before = dataset_path.read_bytes()
        result = self.cli('run','--dataset',dataset_path,'--output-dir',target)
        self.assertEqual(result.returncode,0,result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report['metrics']['all_cases']['accuracy'],0)
        self.assertEqual(report['status'],'complete')
        self.assertEqual(json.loads((target/'report.json').read_text(encoding='utf-8')),report)
        self.assertEqual((target/'report.md').read_text(encoding='utf-8'),evaluation_markdown(report))
        self.assertEqual(dataset_path.read_bytes(),before)
        self.assertNotIn('合成评估正文',result.stdout)

    def test_remote_without_connect_is_rejected_and_invalid_config_retains_failures(self):
        path = self.root/'dataset.json'
        path.write_text(json.dumps(self.ready()),encoding='utf-8')
        result = self.cli('run','--dataset',path,'--backend','local')
        self.assertEqual(result.returncode,2)
        with patch.dict(os.environ,{'LLM_BASE_URL':'file:///private-config'}):
            result = self.cli('run','--dataset',path,'--backend','local','--connect')
        self.assertEqual(result.returncode,1,result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report['metrics']['outcomes']['unavailable'],8)
        self.assertNotIn('private-config',result.stdout+result.stderr)

    def test_existing_source_input_or_link_output_is_rejected_without_overwrite(self):
        self.ready()
        before = self.a.read_bytes()
        for target in (self.batch,self.batch/'new',ROOT/'data/evaluation_should_not_exist'):
            result = self.cli(*self.prepare_args(),'--output-dir',target)
            self.assertEqual(result.returncode,1,result.stderr)
            self.assertEqual(json.loads(result.stdout)['status'],'invalid_input')
            if target!=self.batch:
                self.assertFalse(target.exists())
        self.assertEqual(self.a.read_bytes(),before)

    def test_malformed_duplicate_nonfinite_or_tampered_dataset_never_runs(self):
        path = self.root/'dataset.json'
        dataset = self.ready()
        for raw in ('not-json','{"protocol":1,"protocol":2}','{"x":NaN}',json.dumps({**dataset,'dataset_sha256':'0'*64})):
            path.write_text(raw,encoding='utf-8')
            result = self.cli('run','--dataset',path,'--output-dir',self.root/'must_not_exist')
            self.assertEqual(result.returncode,1)
            self.assertEqual(json.loads(result.stdout)['status'],'invalid_input')
            self.assertFalse((self.root/'must_not_exist').exists())

    def test_original_data_and_all_historical_reports_remain_byte_identical(self):
        protected = [*(ROOT/'data').glob('*.csv'),*(ROOT/'reports').rglob('*.json'),*(ROOT/'reports').rglob('*.md')]
        before = [path.read_bytes() for path in protected]
        dataset_path = self.root/'dataset.json'
        dataset_path.write_text(json.dumps(self.ready()),encoding='utf-8')
        result = self.cli('run','--dataset',dataset_path)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(before,[path.read_bytes() for path in protected])

    def test_repository_pending_snapshot_matches_actual_unfinished_annotation_files(self):
        folder = ROOT/'reports/moderation_evaluation_pending_v1'
        saved = json.loads((folder/'report.json').read_text(encoding='utf-8'))
        batch = ROOT/'reports/annotation_tasks'
        actual = prepare_reference(ROOT/'data/texts.csv',batch/'manifest.json',batch/'annotator_a.csv',
                                   batch/'annotator_b.csv','pending-a','pending-b')
        self.assertEqual(saved,actual)
        self.assertEqual(saved['status'],'needs_annotations')
        self.assertEqual(saved['coverage'],{'completed_a':0,'completed_b':0,'paired':0})
        self.assertEqual(saved['sample_size'],100)
        self.assertIsNone(saved['metrics'])
        self.assertIsNone(saved['dataset'])
        self.assertEqual((folder/'report.md').read_text(encoding='utf-8'),evaluation_markdown(saved))


if __name__=='__main__':
    unittest.main()
