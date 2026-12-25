# 推荐缓存路径性能对照

协议：recommendation_cache_path_benchmark_v1；状态：complete。

本机单进程串行调用实际推荐函数，再校验响应并序列化JSON；不是HTTP或线上性能。

| 路径 | 样本数 | 平均ms | P50 ms | P95 ms | 最大ms |
|---|---:|---:|---:|---:|---:|
| miss | 180 | 1.924874 | 1.760000 | 3.157500 | 3.465400 |
| hit | 180 | 0.594002 | 0.507100 | 1.216600 | 1.835100 |

每项完整结果与未计时参考逐字比较，排名、分数、解释及序列化结果一致；同时核对实际命中/未命中、评分调用次数。
P95采用排序后第ceil(0.95×n)项。JSON保留每条原始纳秒耗时、阶段、调用次数、缓存计数差、结果及实现/输入指纹。

## 阶段P95（ms，不能相加）

| 阶段 | miss | hit |
|---|---:|---:|
| version_read | 0.351400 | 0.379500 |
| content_snapshot | 0.329700 | 0.000000 |
| score | 0.396700 | 0.000000 |
| kernel_probe | 0.306900 | 0.000000 |
| evidence_init | 0.237000 | 0.000000 |
| evidence_explain | 0.438900 | 0.000000 |
| new_content_explain | 0.000000 | 0.000000 |
| cache_get | 0.004700 | 0.475400 |
| cache_set | 0.448300 | 0.000000 |
| cache_sync | 0.004800 | 0.002600 |
| endpoint_other | 0.557300 | 0.026700 |
| boundary_validation | 0.303500 | 0.324000 |
| json | 0.082900 | 0.082100 |

## 限制

- No HTTP/TCP, browser, concurrent load, live publication or remote LLM timings.
- Forced miss is not an earlier Git revision or cache-disabled deployment.
- Priming, invalidation, imports, fitting, warmup, reference comparison and report writing are excluded.
- Instrumentation adds overhead; phase P95 values must not be summed.
- TTL is pinned to 3600 seconds for this benchmark, not the default 60-second expiry workload.
- Small fixed six-key workload and empty online database do not model campus traffic or capacity churn.
- Local samples are not an SLA, independent replications or statistical significance evidence.
