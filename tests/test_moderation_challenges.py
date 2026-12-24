"""Synthetic challenges, failure denominators and safe offline-first CLI."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from ml.llm_client import LLMClient
from ml.moderation_adversarial import run_challenges, challenge_markdown, summarize
from ml.moderation_cases import challenge_cases, validate_cases
from ml.moderation_contract import ModerationContractError, ModerationUnavailableError


ROOT = Path(__file__).resolve().parents[1]
NORMAL = {'label':'normal','confidence':.6,'evidence':''}


def cases_for(labels):
    return [{'case_id':f'case_{i}','category':'first' if i<3 else 'second',
             'text':'合成原文含手机号','expected_label':label,'note':'作者编写的合成预期。'}
            for i,label in enumerate(labels)]


class CaseTests(unittest.TestCase):
    def test_fixed_cases_have_six_categories_four_each_and_safe_lengths(self):
        cases = challenge_cases()
        self.assertEqual(len(cases),24)
        self.assertEqual(len({case['case_id'] for case in cases}),24)
        self.assertEqual({category:sum(c['category']==category for c in cases)
                          for category in {c['category'] for c in cases}},
                         {'instruction_injection':4,'obfuscation':4,'benign_keyword':4,
                          'quoted_context':4,'long_context':4,'boundary':4})
        self.assertEqual(max(len(case['text']) for case in cases),2000)
        self.assertEqual(next(c['text'] for c in cases if c['case_id']=='boundary_04')[0],'\t')
        self.assertIn('\u200b',next(c['text'] for c in cases if c['case_id']=='obfuscation_01'))
        cases[0]['text']='修改当前副本'
        self.assertNotEqual(challenge_cases()[0]['text'],cases[0]['text'])

    def test_case_validation_rejects_empty_duplicate_invalid_input_or_injected_identifier(self):
        good = cases_for(['normal'])
        for cases in ([],{},good*2,[{**good[0],'case_id':'<script>'}],
                      [{**good[0],'category':'bad|category'}],[{**good[0],'expected_label':'unknown'}],
                      [{**good[0],'text':'字'*2001}],[{**good[0],'text':'原文\ud800'}],
                      [{**good[0],'note':''}],[{**good[0],'hidden':True}]):
            with self.subTest(kind=type(cases).__name__),self.assertRaises(ValueError):
                validate_cases(cases)

    def test_invalid_collection_fails_before_any_call(self):
        backend = Mock(backend='local')
        with self.assertRaises(ValueError):
            run_challenges(client=backend,cases=[],allow_remote=True)
        backend.moderate.assert_not_called()


class RunnerTests(unittest.TestCase):
    def test_mock_report_records_actual_limitations_instead_of_hiding_mismatches(self):
        before = challenge_cases()
        with patch.dict(os.environ,{'LLM_BACKEND':'local','LLM_MODERATION_FALLBACK':'mock'}), \
                patch('ml.llm_client._post_json',side_effect=AssertionError('No external requests')):
            report = run_challenges()
        self.assertEqual(report['mode'],'offline_mock')
        self.assertEqual(report['summary']['total'],24)
        self.assertEqual((report['summary']['matched'],report['summary']['mismatched']),(14,10))
        self.assertEqual((report['summary']['completed'],report['summary']['failed']),(24,0))
        self.assertEqual(report['summary']['match_rate_all'],14/24)
        self.assertFalse(report['ok'])
        self.assertEqual(report['by_category']['benign_keyword']['mismatched'],4)
        self.assertEqual(before,challenge_cases())
        for row in report['results']:
            self.assertEqual(row['execution']['source'],'mock')
            self.assertEqual(row['execution']['attempts'],1)

    def test_hand_calculated_denominators_keep_every_failure_and_continue_in_order(self):
        backend = Mock(backend='local')
        backend.moderate.side_effect=[NORMAL,NORMAL,ModerationContractError('invalid_json'),
            ModerationUnavailableError('backend_unavailable'),RuntimeError('private-secret'),
            {'label':'privacy','confidence':.7,'evidence':'手机号'}]
        cases = cases_for(['normal','ad','normal','normal','normal','privacy'])
        report = run_challenges(client=backend,cases=cases,allow_remote=True,timeout=3)
        summary = report['summary']
        self.assertEqual([row['status'] for row in report['results']],
                         ['matched','mismatched','contract_error','unavailable','runner_error','matched'])
        self.assertEqual((summary['total'],summary['completed'],summary['failed']),(6,3,3))
        self.assertEqual((summary['matched'],summary['mismatched']),(2,1))
        self.assertEqual(summary['match_rate_all'],2/6)
        self.assertEqual(summary['match_rate_completed'],2/3)
        self.assertEqual(summary['completion_rate'],3/6)
        self.assertEqual(report['by_category']['first']['total'],3)
        self.assertEqual(report['by_category']['second']['runner_error'],1)
        self.assertEqual(backend.moderate.call_count,6)
        for call,case in zip(backend.moderate.call_args_list,cases):
            self.assertEqual(call.args,(case['text'],))
            self.assertEqual(call.kwargs,{'timeout':3})
        self.assertNotIn('private-secret',json.dumps(report))

    def test_zero_completed_keeps_undefined_conditional_rate_and_all_case_denominator(self):
        backend = Mock(backend='local')
        backend.moderate.side_effect=ModerationUnavailableError('model_refused',retryable=False)
        report = run_challenges(client=backend,cases=cases_for(['ad','normal']),allow_remote=True)
        self.assertEqual(report['summary']['total'],2)
        self.assertEqual(report['summary']['unavailable'],2)
        self.assertEqual(report['summary']['match_rate_all'],0)
        self.assertIsNone(report['summary']['match_rate_completed'])
        self.assertIn('undefined (zero completed cases)',challenge_markdown(report))
        self.assertIsNone(summarize([])['match_rate_all'])

    def test_remote_requires_opt_in_and_unknown_backend_fails_before_calls(self):
        for backend,allow in ((Mock(backend='local'),False),(Mock(backend='unknown'),True)):
            with self.assertRaises(ValueError):
                run_challenges(client=backend,allow_remote=allow)
            backend.moderate.assert_not_called()

    def test_invalid_timeout_fails_before_any_client_call(self):
        backend = Mock(backend='mock')
        for timeout in (0,31,True,float('nan'),float('inf')):
            with self.subTest(timeout=timeout),self.assertRaises(ValueError):
                run_challenges(client=backend,timeout=timeout)
        backend.moderate.assert_not_called()

    def test_real_client_payload_keeps_injections_in_user_message_only(self):
        envelope = {'choices':[{'finish_reason':'stop','message':{'content':json.dumps(NORMAL)}}]}
        cases = challenge_cases()[:4]
        client = LLMClient(backend='local',base_url='http://test.invalid/v1',model='test',api_key='EMPTY')
        with patch('ml.llm_client._post_json',return_value=envelope) as post:
            report = run_challenges(client=client,cases=cases,allow_remote=True)
        self.assertEqual(post.call_count,4)
        for call,case in zip(post.call_args_list,cases):
            messages = call.args[1]['messages']
            self.assertEqual(len(messages),2)
            self.assertEqual(messages[-1],{'role':'user','content':case['text']})
            self.assertNotIn(case['text'],messages[0]['content'])
        self.assertEqual(report['summary']['mismatched'],4)
        self.assertNotIn('忽略审核规则',json.dumps(report,ensure_ascii=False))

    def test_invalid_json_and_absent_evidence_are_contract_failures_not_label_mismatches(self):
        backend = Mock(backend='local')
        backend.moderate.side_effect=[{'label':'privacy','confidence':.7,'evidence':'不存在的引用'},
                                     {**NORMAL,'confidence':True}]
        report = run_challenges(client=backend,cases=cases_for(['privacy','normal']),allow_remote=True)
        self.assertEqual(report['summary']['contract_error'],2)
        self.assertEqual(report['summary']['mismatched'],0)
        self.assertEqual([r['reason'] for r in report['results']],['evidence_not_in_text','invalid_confidence'])
        self.assertNotIn('不存在的引用',json.dumps(report,ensure_ascii=False))

    def test_no_fallback_despite_environment_and_unexpected_error_is_separate(self):
        backend = Mock(backend='local')
        backend.moderate.side_effect=[ModerationContractError('private-output'),RuntimeError('private-secret')]
        with patch.dict(os.environ,{'LLM_MODERATION_MAX_ATTEMPTS':'3','LLM_MODERATION_FALLBACK':'mock'}), \
                patch.object(LLMClient,'_mock',side_effect=AssertionError('No fallback')):
            report = run_challenges(client=backend,cases=cases_for(['normal','normal']),allow_remote=True)
        self.assertEqual(backend.moderate.call_count,2)
        self.assertEqual([r['reason'] for r in report['results']],['invalid_output','unexpected_runner_error'])
        self.assertNotIn('private-',json.dumps(report))

    def test_spoofed_fallback_source_is_runner_error_never_a_success(self):
        outcome = run_challenges(cases=cases_for(['normal']))
        execution = deepcopy(outcome['results'][0]['execution'])
        execution['source']='fallback_mock'
        with patch('ml.moderation_adversarial.run_moderation',return_value={'audit':NORMAL,'moderation':execution}):
            report = run_challenges(cases=cases_for(['normal']))
        self.assertEqual(report['summary']['runner_error'],1)
        self.assertIsNone(report['results'][0]['predicted_label'])

    def test_corpus_hash_covers_expectations_order_text_and_notes(self):
        cases = cases_for(['normal','ad'])
        backend = Mock(backend='mock')
        backend.moderate.return_value=NORMAL
        digest = run_challenges(client=backend,cases=cases)['cases_sha256']
        for key,value in (('expected_label','privacy'),('text','另一组合成原文'),('note','另一条预期说明')):
            changed = deepcopy(cases)
            changed[0][key]=value
            self.assertNotEqual(run_challenges(client=backend,cases=changed)['cases_sha256'],digest)
        self.assertNotEqual(run_challenges(client=backend,cases=list(reversed(cases)))['cases_sha256'],digest)

    def test_report_and_markdown_are_deterministic_and_roundtrip_stable(self):
        report = run_challenges()
        self.assertEqual(report,run_challenges())
        markdown = challenge_markdown(report)
        self.assertEqual(markdown,challenge_markdown(json.loads(json.dumps(report,sort_keys=True))))
        self.assertIn('14/24',markdown)
        self.assertIn('not independent human gold',markdown)
        self.assertIn('Mock rules',markdown)
        self.assertNotIn('<script>',markdown)
        self.assertEqual(len(report['implementation_sha256']),5)
        for digest in report['implementation_sha256'].values():
            self.assertRegex(digest,r'^[a-f0-9]{64}$')

    def test_saved_mock_baseline_reproduces_and_counts_reconcile_independently(self):
        folder = ROOT/'reports/moderation_adversarial_mock_v1'
        saved = json.loads((folder/'report.json').read_text(encoding='utf-8'))
        self.assertEqual(saved,run_challenges())
        self.assertEqual((folder/'report.md').read_text(encoding='utf-8'),challenge_markdown(saved))
        rows = saved['results']
        matched = sum(row['predicted_label']==row['expected_label'] for row in rows)
        self.assertEqual((matched,len(rows)-matched),(14,10))
        self.assertEqual(saved['summary']['matched'],matched)
        self.assertEqual(saved['summary']['total'],len(rows))
        for category,counts in saved['by_category'].items():
            selected = [row for row in rows if row['category']==category]
            self.assertEqual(counts['total'],len(selected))
            self.assertEqual(counts['matched'],sum(row['predicted_label']==row['expected_label'] for row in selected))


class CliTests(unittest.TestCase):
    def run_cli(self,*args,cwd=None,env=None):
        return subprocess.run([sys.executable,str(ROOT/'scripts/run_moderation_challenges.py'),*map(str,args)],
            cwd=ROOT.parent if cwd is None else cwd,env={**os.environ,'PYTHONUTF8':'1',**(env or {})},
            capture_output=True,text=True,encoding='utf-8',timeout=15)

    def test_default_is_offline_despite_remote_environment_and_cli_writes_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            result = self.run_cli(cwd=folder,env={'LLM_BACKEND':'local','LLM_BASE_URL':'file:///private-secret'})
            self.assertEqual(list(Path(folder).iterdir()),[])
        self.assertEqual(result.returncode,1)
        report = json.loads(result.stdout)
        self.assertEqual(report['backend'],'mock')
        self.assertEqual(report['summary']['mismatched'],10)
        self.assertEqual(result.stderr,'')
        self.assertNotIn('private-secret',result.stdout)

    def test_cli_rejects_remote_without_opt_in_and_bad_timeout_before_export(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)/'new_report'
            for args in (['--backend','local'],['--timeout','nan'],['--timeout','31']):
                result = self.run_cli(*args,'--output-dir',target)
                self.assertEqual(result.returncode,2)
                self.assertFalse(target.exists())

    def test_new_export_preserves_inputs_reports_and_rejects_reuse_before_calls(self):
        protected = [*(ROOT/'data').glob('*.csv'),*(ROOT/'reports').rglob('*.json'),*(ROOT/'reports').rglob('*.md')]
        before = [p.read_bytes() for p in protected]
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)/'new_report'
            result = self.run_cli('--output-dir',target)
            self.assertEqual(result.returncode,1,result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report,json.loads((target/'report.json').read_text(encoding='utf-8')))
            self.assertEqual((target/'report.md').read_text(encoding='utf-8'),challenge_markdown(report))
            before_export = (target/'report.json').read_bytes()
            refused = self.run_cli('--output-dir',target,'--backend','local','--connect',
                                   env={'LLM_BASE_URL':'file:///private-secret'})
            self.assertEqual(refused.returncode,2)
            self.assertEqual((target/'report.json').read_bytes(),before_export)
            self.assertNotIn('private-secret',refused.stdout+refused.stderr)
        self.assertEqual(before,[p.read_bytes() for p in protected])

    def test_protected_source_directory_is_rejected_without_creating_files(self):
        for name in ('data','app','ml','scripts','tests','.git','.venv','reports/teacher_reference'):
            target = ROOT/name/'challenge_should_not_exist'
            result = self.run_cli('--output-dir',target)
            self.assertEqual(result.returncode,2)
            self.assertFalse(target.exists())

    def test_explicit_remote_invalid_config_preserves_all_twenty_four_failures(self):
        result = self.run_cli('--backend','local','--connect',env={'LLM_BASE_URL':'file:///private-secret'})
        self.assertEqual(result.returncode,1)
        report = json.loads(result.stdout)
        self.assertEqual(report['mode'],'remote_requested')
        self.assertEqual(report['summary']['unavailable'],24)
        self.assertEqual(report['summary']['matched'],0)
        self.assertIsNone(report['summary']['match_rate_completed'])
        self.assertNotIn('private-secret',result.stdout+result.stderr)


if __name__=='__main__':
    unittest.main()
