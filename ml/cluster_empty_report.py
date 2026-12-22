"""Fixed empty-cluster regression cases and a descriptive project-data check."""
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from ml.cluster import kmeans
from ml.data import build_matrix, load_all
from ml.quality import check_data


PROTOCOL = 'kmeans_empty_cluster_diagnostic_v1'


def _run_case(X, k, iters):
    results = []
    for action in ('keep', 'farthest'):
        labels, centers, inertia, info = kmeans(
            X, k, seed=42, iters=iters, init='random', empty_action=action, return_info=True)
        results.append({'empty_action': action, 'inertia': inertia, 'centers': centers.tolist(),
                        'labels': labels.tolist(), 'diagnostics': info})
    return results


def analyze_cluster_empty(data_dir='data'):
    quality = check_data(data_dir)
    report = {'schema_version': 1, 'protocol': PROTOCOL, 'ok': quality['ok'],
              'status': quality['status'], 'quality': quality, 'analysis': None}
    if not quality['ok']:
        return report
    try:
        cases = []
        for name, values, k, iters in (
                ('recoverable_duplicate_seeds', [0, 0, 0, 0, 10, 20], 3, 100),
                ('identical_rows', [1, 1, 1, 1], 3, 100),
                ('fewer_distinct_rows_than_k', [0, 0, 10, 10], 4, 100),
                ('one_update_budget', [0, 0, 0, 0, 10, 20], 3, 1)):
            X = np.asarray(values, dtype=float)[:, None]
            cases.append({'name': name, 'input': X.tolist(), 'k': k, 'iters': iters,
                          'results': _run_case(X, k, iters)})
        data = load_all(data_dir)
        R = build_matrix(data['inter'], len(data['users']), len(data['items']))
        X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
        root = Path(__file__).resolve().parent
        report['analysis'] = {
            'environment': {'python': platform.python_version(), 'numpy': np.__version__},
            'implementation_sha256': {name: hashlib.sha256(
                (root / name).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
                for name in ('cluster.py', 'cluster_empty_report.py', 'data.py')},
            'source_content_sha256': hashlib.sha256(json.dumps(
                data, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest(),
            'configuration': {'seed': 42, 'init': 'random', 'selection': False,
                              'empty_actions': ['keep', 'farthest'], 'sample_indices': 'zero-based input row order'},
            'synthetic_cases': cases,
            'project_case': {'features': 'all binary interactions / (row_l2_norm + 1e-9), float32',
                             'shape': list(X.shape), 'k': 2, 'iters': 100,
                             'user_ids': [f'u{i + 1:04d}' for i in range(len(X))],
                             'results': _run_case(X, 2, 100)},
        }
        report['status'] = 'warn'
    except (OSError, UnicodeError, KeyError, ValueError, FloatingPointError) as error:
        report.update(ok=False, status='fail',
                      error=f'Cannot complete empty-cluster diagnostic ({type(error).__name__}).')
    return report


def cluster_empty_markdown(report):
    lines = ['# K-Means 空簇与重复点诊断', '']
    if not report['ok'] or report['analysis'] is None:
        return '\n'.join(lines + ['诊断未完整完成，不报告部分结果。', ''])
    analysis = report['analysis']
    lines += [f"协议：{report['protocol']}；固定 seed=42、random 初始化。", '',
              '合成小样例仅作算法回归，不替换六张项目 CSV；每个样例的 k 和更新预算预先固定。', '',
              '| 样例 | 策略 | SSE | 实际簇数 / k | 恢复次数 | 更新次数 | 分配稳定 |',
              '|---|---|---|---|---|---|---|']
    cases = analysis['synthetic_cases'] + [{'name': 'project_all_interactions', **analysis['project_case']}]
    for case in cases:
        for row in case['results']:
            info = row['diagnostics']
            lines.append(f"| {case['name']} | {row['empty_action']} | {row['inertia']:.6f} | "
                         f"{info['effective_k']} / {case['k']} | {len(info['repair_events'])} | "
                         f"{info['n_iter']} | {info['converged']} |")
    lines += ['', '## 恢复和停止规则', '',
              '先更新非空簇均值，再按空簇编号依次恢复。每次选取到有效均值及本轮已恢复质心的'
              '最小平方距离最大的样本；并列取原始行序首项。补入后更新剩余距离，不重复抢同一正残差点。'
              '不强行搬移标签，不从单点簇夺走样本，也不扰动重复值。keep 为旧策略对照。', '',
              '最大残差为零时停止本轮恢复，记录 no_positive_squared_distance。'
              '不同坐标少于 k 时，按首质心处理并列的最近分配不能得到 k 个非空簇；'
              '报告保留请求 k、不同坐标数、实际簇数和未占用质心编号。', '',
              '每次完整的均值更新/恢复后重新分配；分配不变才记 converged=True。'
              '该标记仅表示分配稳定，不保证 k 个非空簇或全局最优。预算耗尽且分配仍变化时'
              '记 iteration_limit；标签始终对应返回质心的最近分配，SSE 与之匹配，'
              '此时质心未必是最终分组均值。', '',
              'JSON 保留全部小样例、标签、质心、未舍入 SSE、恢复行索引（从 0 开始）、'
              '恢复前平方距离及停止原因。未修改输入、未做随机重试或种子选择。', '',
              '项目数据对照使用全量 320×60 二值交互行归一化特征；仅作固定 k=2 的描述性检查，'
              '不是留出性能，也不证明恢复策略在一般数据上更优。'
              '旧初始化报告及所有历史报告保持原样；多种子、k 搜索、轮廓系数校验和分群解释仍待完成。', '']
    return '\n'.join(lines)
