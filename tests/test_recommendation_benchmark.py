"""Independent quantile math, safe export, failure denominators and real CLI run."""
import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from ml.recommendation_benchmark import (WORKLOAD,PHASES,PhaseRecorder,benchmark_markdown,
    fingerprint,run_benchmark,summarize_ns,summarize_samples)
from scripts import benchmark_recommendation as cli


ROOT=Path(__file__).resolve().parents[1]


def fake_samples():
    return [{'scenario':scenario,'user_id':uid,'k':k,'status':'ok','correct':True,'path_ok':True,
             'total_ns':10_000_000,'endpoint_ns':7_000_000,'boundary_validation_ns':2_000_000,
             'json_ns':1_000_000,'endpoint_other_ns':7_000_000,
             'phase_ns':{phase:0 for phase in PHASES}}
            for scenario in ('miss','hit') for uid,k in WORKLOAD]


class BenchmarkMathTests(unittest.TestCase):
    def test_nearest_rank_hand_calculation_unsorted_and_repeated(self):
        stats=summarize_ns([value*1_000_000 for value in reversed(range(1,21))])
        self.assertEqual(stats,{'count':20,'min_ms':1.,'mean_ms':10.5,'p50_ms':10.,'p95_ms':19.,'max_ms':20.})
        self.assertEqual(summarize_ns([9,1])['p95_ms'],9/1e6)
        self.assertEqual(summarize_ns([3,3,3])['p50_ms'],3/1e6)

    def test_invalid_or_empty_timing_samples_rejected(self):
        for values in ([],[-1],[True],[1.5],[float('nan')]):
            with self.subTest(values=values),self.assertRaises(ValueError):
                summarize_ns(values)

    def test_summary_grouping_counts_and_json_roundtrip(self):
        samples=fake_samples()
        summary=summarize_samples(samples,12)
        self.assertEqual(summary['hit']['overall']['total']['count'],6)
        self.assertEqual(summary['miss']['by_key']['u0001:10']['total']['count'],1)
        self.assertEqual(summary['hit']['overall']['total']['p95_ms'],10.)
        self.assertEqual(summarize_samples(json.loads(json.dumps(samples)),12),summary)

    def test_failed_incorrect_wrong_path_or_incomplete_run_suppresses_all_metrics(self):
        for field,value in (('status','sample_failed'),('correct',False),('path_ok',False),('endpoint_other_ns',-1)):
            samples=fake_samples()
            samples[0][field]=value
            self.assertIsNone(summarize_samples(samples,12))
        self.assertIsNone(summarize_samples(fake_samples()[:-1],12))
        self.assertIsNone(summarize_samples(fake_samples()[:6],6))

    def test_phase_recorder_is_inactive_outside_samples_and_records_exceptions(self):
        ticks=iter([100,140,200,270])
        recorder=PhaseRecorder(clock=lambda:next(ticks))
        wrapped=recorder.wrap(lambda value:value+1,'score')
        self.assertEqual(wrapped(2),3)
        self.assertEqual(recorder.calls['score'],0)
        recorder.active=True
        self.assertEqual(wrapped(2),3)
        self.assertEqual((recorder.times['score'],recorder.calls['score']),(40,1))
        def fail():
            raise RuntimeError('private content')
        with self.assertRaises(RuntimeError):
            recorder.wrap(fail,'version_read')()
        self.assertEqual(recorder.times['version_read'],70)
        recorder.reset()
        self.assertEqual(sum(recorder.times.values()),0)

    def test_fingerprint_stable_with_key_order_but_sensitive_to_result_order(self):
        self.assertEqual(fingerprint({'a':1,'b':2}),fingerprint({'b':2,'a':1}))
        self.assertNotEqual(fingerprint([1,2]),fingerprint([2,1]))

    def test_argument_bounds_and_shared_process_rejected_before_app_import(self):
        for kwargs in ({'repeats':1},{'repeats':101},{'repeats':True},{'warmup_rounds':0},{'warmup_rounds':6}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                run_benchmark(**kwargs)
        with patch.dict(sys.modules,{'app.main':object()}),self.assertRaises(ValueError):
            run_benchmark(repeats=2)

    def test_markdown_failure_no_partial_numbers_and_success_reproducible(self):
        report={'protocol':'test','status':'failed','summary':None}
        self.assertNotIn('| miss |',benchmark_markdown(report))
        report.update(status='complete',summary=summarize_samples(fake_samples(),12),limitations=['local only'])
        self.assertIn('| miss | 6 |',benchmark_markdown(report))
        self.assertEqual(benchmark_markdown(report),benchmark_markdown(json.loads(json.dumps(report))))

    def test_output_protection_rejects_existing_and_source_directories(self):
        for path in (ROOT,ROOT/'data/new_benchmark',ROOT/'docs/new_benchmark',ROOT/'reports/teacher_reference/new_benchmark'):
            with self.subTest(path=path),self.assertRaises(ValueError):
                cli.validate_output(path)
        with tempfile.TemporaryDirectory() as directory:
            new=Path(directory)/'new'
            cli.validate_output(new)
            new.mkdir()
            with self.assertRaises(ValueError):
                cli.validate_output(new)

    def test_unequal_key_mix_cannot_publish_aggregate_metrics(self):
        samples=fake_samples()
        samples[0]['user_id']='u0320'
        self.assertIsNone(summarize_samples(samples,12))

    def test_cli_setup_error_is_sanitized_and_has_no_summary(self):
        import io
        output=io.StringIO()
        output.reconfigure=lambda **kwargs:None
        with patch.object(cli,'run_benchmark',side_effect=ValueError('private path or content')), \
                patch.object(cli.sys,'stdout',output):
            self.assertEqual(cli.main(['--repeats','2']),1)
        report=json.loads(output.getvalue())
        self.assertIsNone(report['summary'])
        self.assertNotIn('private',output.getvalue())


class BenchmarkCliTests(unittest.TestCase):
    def test_single_request_failure_retains_denominator_continues_and_hides_metrics(self):
        code='''
import json
from unittest.mock import patch
import ml.recommendation_benchmark as benchmark
original=benchmark.measure_sample
calls=0
def fail_once(*args,**kwargs):
    global calls
    calls+=1
    if calls==1:
        raise RuntimeError('private-request-content')
    return original(*args,**kwargs)
with patch.object(benchmark,'measure_sample',side_effect=fail_once):
    report=benchmark.run_benchmark(repeats=2,warmup_rounds=1)
print(json.dumps(report))
'''
        result=subprocess.run([sys.executable,'-c',code],cwd=ROOT,capture_output=True,text=True,
                              encoding='utf-8',timeout=45,env=dict(os.environ,PYTHONUTF8='1'))
        self.assertEqual(result.returncode,0,result.stderr)
        report=json.loads(result.stdout)
        self.assertEqual((report['planned_samples'],len(report['samples']),report['failed_samples']),(24,24,1))
        self.assertEqual(report['status'],'failed')
        self.assertIsNone(report['summary'])
        self.assertEqual(sum(s['status']=='ok' for s in report['samples']),23)
        self.assertNotIn('private-request-content',result.stdout)

    def test_real_run_paths_phases_correctness_sources_and_new_directory_export(self):
        protected=list((ROOT/'data').glob('*.csv'))+[p for p in (ROOT/'reports').rglob('*') if p.is_file()]
        before={p:p.read_bytes() for p in protected}
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'run'
            command=[sys.executable,str(ROOT/'scripts/benchmark_recommendation.py'),
                     '--repeats','2','--warmup-rounds','1','--output-dir',str(output)]
            env=dict(os.environ,LLM_BACKEND='not-a-backend',RECOMMEND_CACHE_MAX_ENTRIES='invalid',
                     LLM_MODERATION_MAX_ATTEMPTS='invalid',PYTHONUTF8='1')
            result=subprocess.run(command,cwd=directory,env=env,capture_output=True,text=True,encoding='utf-8',timeout=45)
            self.assertEqual(result.returncode,0,result.stderr+result.stdout)
            report=json.loads(result.stdout)
            self.assertEqual(report,json.loads((output/'report.json').read_text(encoding='utf-8')))
            self.assertEqual(benchmark_markdown(report),(output/'report.md').read_text(encoding='utf-8'))
            self.assertEqual((report['planned_samples'],len(report['samples']),report['failed_samples']),(24,24,0))
            self.assertTrue(report['source_unchanged'])
            for name,digest in report['source_sha256'].items():
                self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),digest,name)
            references={(r['user_id'],r['k']):r for r in report['references']}
            self.assertEqual(references[('u0001',10)]['count'],0)
            for sample in report['samples']:
                self.assertTrue(sample['correct'])
                self.assertTrue(sample['path_ok'])
                self.assertEqual(sample['response_sha256'],references[(sample['user_id'],sample['k'])]['sha256'])
                self.assertEqual(sample['total_ns'],sample['endpoint_ns']+sample['boundary_validation_ns']+sample['json_ns'])
                self.assertEqual(sample['endpoint_ns'],sample['endpoint_other_ns']+sum(sample['phase_ns'].values()))
                self.assertEqual(sample['phase_calls']['cache_sync'],1 if sample['scenario']=='hit' else 2)
                if sample['scenario']=='hit':
                    self.assertEqual(sample['phase_ns']['score'],0)
                    self.assertEqual(sample['phase_ns']['cache_set'],0)
                else:
                    self.assertGreater(sample['phase_ns']['score'],0)
                    self.assertGreater(sample['phase_ns']['kernel_probe'],0)
            self.assertEqual(report['summary'],summarize_samples(report['samples'],24))
            saved=(output/'report.json').read_bytes()
            result=subprocess.run(command,cwd=directory,env=env,capture_output=True,text=True,encoding='utf-8',timeout=10)
            self.assertEqual(result.returncode,1)
            self.assertIsNone(json.loads(result.stdout)['summary'])
            self.assertEqual((output/'report.json').read_bytes(),saved)
        self.assertEqual(before,{p:p.read_bytes() for p in protected})


class SavedBenchmarkTests(unittest.TestCase):
    def test_saved_measurements_summary_markdown_provenance_and_balanced_order(self):
        directory=ROOT/'reports/recommendation_cache_performance_v1'
        report=json.loads((directory/'report.json').read_text(encoding='utf-8'))
        self.assertEqual((report['status'],report['planned_samples'],report['failed_samples']),('complete',360,0))
        self.assertEqual(report['summary'],summarize_samples(report['samples'],360))
        self.assertEqual(benchmark_markdown(report),(directory/'report.md').read_text(encoding='utf-8'))
        # Archived source digests describe that run, not a requirement that later
        # legitimate commits keep source files byte-identical forever.
        self.assertIn('app/main.py',report['source_sha256'])
        for digest in report['source_sha256'].values():
            self.assertEqual(len(digest),64)
            int(digest,16)
        workload=[{key:s[key] for key in ('pair_id','round','user_id','k','scenario')} for s in report['samples']]
        self.assertEqual(fingerprint(workload),report['workload_sha256'])
        references={(s['user_id'],s['k']):s['sha256'] for s in report['references']}
        for sample in report['samples']:
            self.assertTrue(sample['correct'] and sample['path_ok'])
            self.assertEqual(sample['response_sha256'],references[(sample['user_id'],sample['k'])])
            self.assertEqual(sample['endpoint_ns'],sample['endpoint_other_ns']+sum(sample['phase_ns'].values()))
        pairs=[report['samples'][i:i+2] for i in range(0,360,2)]
        for pair in pairs:
            self.assertEqual(pair[0]['pair_id'],pair[1]['pair_id'])
            self.assertEqual({s['scenario'] for s in pair},{'miss','hit'})
        for uid,k in WORKLOAD:
            selected=[pair for pair in pairs if (pair[0]['user_id'],pair[0]['k'])==(uid,k)]
            self.assertEqual(len(selected),30)
            self.assertEqual(sum(pair[0]['scenario']=='hit' for pair in selected),15)


if __name__=='__main__':
    unittest.main()
