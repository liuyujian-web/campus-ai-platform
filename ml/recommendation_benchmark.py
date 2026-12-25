"""Isolated, serial in-process cache path comparison; not an HTTP load test."""
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from importlib import import_module, metadata
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import tempfile
import time
from unittest.mock import patch


ROOT=Path(__file__).resolve().parents[1]
PROTOCOL='recommendation_cache_path_benchmark_v1'
WORKLOAD=[('u0001',10),('u0320',10),('u0100',3),('u0100',10),('u0100',100),('u0200',10)]
PHASES=('version_read','content_snapshot','score','kernel_probe','evidence_init','evidence_explain',
        'new_content_explain','cache_get','cache_set','cache_sync')
COUNTERS=('hits','misses','sets','evictions','expirations','invalidations','invalidated_entries')
SEED=20261219


def fingerprint(value):
    raw=json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def summarize_ns(values):
    """Nearest-rank quantiles, keeping every sample and no interpolation."""
    if not values or any(type(value) is not int or value<0 for value in values):
        raise ValueError('Expected nonnegative integer timing samples.')
    ordered=sorted(values)
    return {'count':len(values),'min_ms':ordered[0]/1e6,'mean_ms':sum(values)/len(values)/1e6,
            'p50_ms':ordered[math.ceil(.5*len(values))-1]/1e6,
            'p95_ms':ordered[math.ceil(.95*len(values))-1]/1e6,'max_ms':ordered[-1]/1e6}


class PhaseRecorder:
    def __init__(self,clock=time.perf_counter_ns):
        self.clock=clock
        self.active=False
        self.reset()

    def reset(self):
        self.times=Counter({key:0 for key in PHASES})
        self.calls=Counter({key:0 for key in PHASES})

    def wrap(self,call,phase):
        def wrapped(*args,**kwargs):
            if not self.active:
                return call(*args,**kwargs)
            key=phase(*args,**kwargs) if callable(phase) else phase
            start=self.clock()
            try:
                return call(*args,**kwargs)
            finally:
                self.times[key]+=self.clock()-start
                self.calls[key]+=1
        return wrapped


def measure_sample(api,adapter,recorder,user_id,k,scenario,expected,*,clock=time.perf_counter_ns):
    """Preparation/invalidation/priming and correctness comparison are not timed."""
    api.ENGINE['cache'].clear()
    if scenario=='hit':
        if api.recommend(user_id,k)!=expected:
            raise ValueError('Cache priming result mismatch.')
    elif scenario!='miss':
        raise ValueError('Unknown benchmark scenario.')
    before=api.ENGINE['cache'].snapshot()
    recorder.reset()
    start=clock()
    recorder.active=True
    try:
        rows=api.recommend(user_id,k)
    finally:
        recorder.active=False
    endpoint_end=clock()
    validated=adapter.validate_python(rows)
    validation_end=clock()
    payload=adapter.dump_json(validated)
    end=clock()
    after=api.ENGINE['cache'].snapshot()
    delta={key:after[key]-before[key] for key in COUNTERS}
    calls=dict(recorder.calls)
    correct=(rows==expected and json.loads(payload)==expected)
    path_ok=(delta=={key:int(key in (('hits',) if scenario=='hit' else ('misses','sets')))
                     for key in COUNTERS}
             and calls['version_read']==1 and calls['cache_get']==1
             and calls['content_snapshot']==int(scenario=='miss')
             and calls['score']==int(scenario=='miss') and calls['kernel_probe']==int(scenario=='miss')
             and calls['cache_set']==int(scenario=='miss'))
    endpoint_ns=endpoint_end-start
    residual=endpoint_ns-sum(recorder.times.values())
    return {'user_id':user_id,'k':k,'scenario':scenario,'correct':correct,'path_ok':path_ok,
            'response_sha256':fingerprint(json.loads(payload)),'result_count':len(rows),
            'endpoint_ns':endpoint_ns,'boundary_validation_ns':validation_end-endpoint_end,
            'json_ns':end-validation_end,'total_ns':end-start,'phase_ns':dict(recorder.times),
            'endpoint_other_ns':residual,'phase_calls':calls,'cache_delta':delta}


def summarize_samples(samples,expected_count):
    """Never promote successful-only timings when a run is incomplete/incorrect."""
    failed=[sample for sample in samples if sample.get('status')!='ok']
    if len(samples)!=expected_count or failed or any(
            not sample['correct'] or not sample['path_ok'] or sample['endpoint_other_ns']<0 for sample in samples):
        return None
    summaries={}
    for scenario in ('miss','hit'):
        selected=[sample for sample in samples if sample['scenario']==scenario]
        counts=Counter((sample['user_id'],sample['k']) for sample in selected)
        if (len(selected)*2!=expected_count or set(counts)!=set(WORKLOAD)
                or len(set(counts.values()))!=1):
            return None
        def group(rows):
            return {'total':summarize_ns([s['total_ns'] for s in rows]),
                    'endpoint':summarize_ns([s['endpoint_ns'] for s in rows]),
                    'boundary_validation':summarize_ns([s['boundary_validation_ns'] for s in rows]),
                    'json':summarize_ns([s['json_ns'] for s in rows]),
                    'endpoint_other':summarize_ns([s['endpoint_other_ns'] for s in rows]),
                    'phases':{phase:summarize_ns([s['phase_ns'][phase] for s in rows]) for phase in PHASES}}
        summaries[scenario]={'overall':group(selected),'by_key':{f'{uid}:{k}':group(
            [s for s in selected if (s['user_id'],s['k'])==(uid,k)]) for uid,k in WORKLOAD}}
    return summaries


def _source_fingerprints():
    names=[f'data/{name}.csv' for name in ('users','items','interactions','social','texts','context')]
    names+=['app/main.py','app/store.py','app/recommendation_cache.py','app/schemas.py',
            'ml/recommend.py','ml/data.py','ml/recommendation_explanations.py',
            'ml/recommendation_benchmark.py','scripts/benchmark_recommendation.py']
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}


def run_benchmark(*,repeats=30,warmup_rounds=2):
    if type(repeats) is not int or not 2<=repeats<=100:
        raise ValueError('Repeats must be an integer from 2 to 100.')
    if type(warmup_rounds) is not int or not 1<=warmup_rounds<=5:
        raise ValueError('Warmup rounds must be an integer from 1 to 5.')
    if 'app.main' in sys.modules:
        raise ValueError('Run benchmark in a fresh dedicated process.')
    source_before=_source_fingerprints()
    clock_info=time.get_clock_info('perf_counter')
    report={'protocol':PROTOCOL,'status':'running','summary':None,'samples':[],
        'created_utc':datetime.now(timezone.utc).isoformat(),
        'scope':'serial in-process endpoint + Pydantic response validation + JSON serialization; not HTTP',
        'configuration':{'repeats':repeats,'warmup_rounds':warmup_rounds,'seed':SEED,
            'workload':[{'user_id':uid,'k':k} for uid,k in WORKLOAD],
            'max_entries':256,'ttl_seconds':3600,'model':'ItemKNN','model_topk':30,
            'online_items':0,'concurrency':1,'quantile':'nearest_rank_ceil_p_times_n',
            'comparison':'current implementation forced misses versus immediately primed hits; not historical code'},
        'environment':{'python':platform.python_version(),'system':platform.system(),
            'release':platform.release(),'machine':platform.machine(),'logical_cpus':os.cpu_count(),
            'versions':{name:metadata.version(name) for name in ('numpy','pydantic','fastapi','uvicorn')},
            'perf_counter_resolution_seconds':clock_info.resolution,
            'perf_counter_monotonic':clock_info.monotonic,
            'thread_environment':{name:os.getenv(name) for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')}},
        'source_sha256':source_before,'references':[],
        'limitations':['No HTTP/TCP, browser, concurrent load, live publication or remote LLM timings.',
            'Forced miss is not an earlier Git revision or cache-disabled deployment.',
            'Priming, invalidation, imports, fitting, warmup, reference comparison and report writing are excluded.',
            'Instrumentation adds overhead; phase P95 values must not be summed.',
            'TTL is pinned to 3600 seconds for this benchmark, not the default 60-second expiry workload.',
            'Small fixed six-key workload and empty online database do not model campus traffic or capacity churn.',
            'Local samples are not an SLA, independent replications or statistical significance evidence.']}
    with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
        env={'CAMPUS_DB_PATH':str(Path(directory)/'benchmark.sqlite3'),'LLM_BACKEND':'mock',
             'RECOMMEND_CACHE_MAX_ENTRIES':'256','RECOMMEND_CACHE_TTL_SECONDS':'3600',
             'LLM_MODERATION_MAX_ATTEMPTS':'1','LLM_MODERATION_TIMEOUT':'10',
             'LLM_MODERATION_BACKOFF':'0','LLM_MODERATION_FALLBACK':'error'}
        stack.enter_context(patch.dict(os.environ,env))
        api=import_module('app.main')
        api._warm()
        from pydantic import TypeAdapter
        adapter=TypeAdapter(list[api.Recommendation])
        references={key:api.recommend(*key) for key in WORKLOAD}
        report['references']=[{'user_id':uid,'k':k,'count':len(rows),'sha256':fingerprint(rows)}
                              for (uid,k),rows in references.items()]
        for _ in range(warmup_rounds):
            for key in WORKLOAD:
                api.ENGINE['cache'].clear()
                for _ in range(2):
                    adapter.dump_json(adapter.validate_python(api.recommend(*key)))
        recorder=PhaseRecorder()
        for target,name,phase in (
            (api.STORE,'content_version','version_read'),(api.STORE,'snapshot_items','content_snapshot'),
            (api.ENGINE['rec'],'score',lambda matrix:'score' if matrix.shape==api.R.shape else 'kernel_probe'),
            (api.ItemKNNEvidence,'__init__','evidence_init'),(api.ItemKNNEvidence,'explain','evidence_explain'),
            (api,'new_content_explanation','new_content_explain'),
            (api.ENGINE['cache'],'get','cache_get'),(api.ENGINE['cache'],'__setitem__','cache_set'),
            (api.ENGINE['cache'],'synchronize_content_version','cache_sync')):
            # Special methods are looked up on the type, not the instance.
            if name=='__setitem__':
                target=type(target)
            stack.enter_context(patch.object(target,name,recorder.wrap(getattr(target,name),phase)))
        pairs=[(repeat,key) for repeat in range(repeats) for key in WORKLOAD]
        random.Random(SEED).shuffle(pairs)
        for pair_id,(repeat,(uid,k)) in enumerate(pairs):
            # Each key gets both orders across rounds (one extra for odd repeats).
            order=('miss','hit') if repeat%2==0 else ('hit','miss')
            for scenario in order:
                base={'pair_id':pair_id,'round':repeat,'user_id':uid,'k':k,'scenario':scenario}
                try:
                    sample=measure_sample(api,adapter,recorder,uid,k,scenario,references[(uid,k)])
                    sample={**base,**sample,'status':'ok'}
                except Exception:
                    # Retain the planned denominator and continue; no exception details/data.
                    recorder.active=False
                    sample={**base,'status':'sample_failed','reason':'request_or_measurement_failed'}
                report['samples'].append(sample)
        report['source_unchanged']=source_before==_source_fingerprints()
        report['summary']=summarize_samples(report['samples'],2*repeats*len(WORKLOAD))
        if not report['source_unchanged']:
            report['summary']=None
        report['status']='complete' if report['summary'] is not None else 'failed'
        report['planned_samples']=2*repeats*len(WORKLOAD)
        report['failed_samples']=sum(s['status']!='ok' or not s.get('correct',False) or not s.get('path_ok',False)
                                     for s in report['samples'])
        report['workload_sha256']=fingerprint([{key:s[key] for key in ('pair_id','round','user_id','k','scenario')}
                                              for s in report['samples']])
    return report


def benchmark_markdown(report):
    lines=['# 推荐缓存路径性能对照','',f"协议：{report['protocol']}；状态：{report['status']}。",'',
           '本机单进程串行调用实际推荐函数，再校验响应并序列化JSON；不是HTTP或线上性能。','']
    if report.get('summary') is None:
        return '\n'.join(lines+['运行未完整通过，不展示成功子集的性能汇总。',''])
    lines+=['| 路径 | 样本数 | 平均ms | P50 ms | P95 ms | 最大ms |','|---|---:|---:|---:|---:|---:|']
    for name in ('miss','hit'):
        summary=report['summary'][name]['overall']['total']
        lines.append(f"| {name} | {summary['count']} | {summary['mean_ms']:.6f} | {summary['p50_ms']:.6f} | {summary['p95_ms']:.6f} | {summary['max_ms']:.6f} |")
    lines+=['','每项完整结果与未计时参考逐字比较，排名、分数、解释及序列化结果一致；同时核对实际命中/未命中、评分调用次数。',
        'P95采用排序后第ceil(0.95×n)项。JSON保留每条原始纳秒耗时、阶段、调用次数、缓存计数差、结果及实现/输入指纹。','',
        '## 阶段P95（ms，不能相加）','','| 阶段 | miss | hit |','|---|---:|---:|']
    for phase in PHASES:
        values=[report['summary'][name]['overall']['phases'][phase]['p95_ms'] for name in ('miss','hit')]
        lines.append(f'| {phase} | {values[0]:.6f} | {values[1]:.6f} |')
    for phase in ('endpoint_other','boundary_validation','json'):
        values=[report['summary'][name]['overall'][phase]['p95_ms'] for name in ('miss','hit')]
        lines.append(f'| {phase} | {values[0]:.6f} | {values[1]:.6f} |')
    lines+=['','## 限制','']+['- '+text for text in report['limitations']]
    return '\n'.join(lines+[''])
