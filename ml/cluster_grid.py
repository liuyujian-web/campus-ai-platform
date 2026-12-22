"""Predeclared multi-seed K-Means comparison; all-interaction internal scores."""
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform

import numpy as np

from ml import cluster
from ml.data import build_matrix, load_all
from ml.quality import check_data


PROTOCOL = 'kmeans_multiseed_grid_v1'
KS = (2, 3, 4, 5, 6, 8)
SEEDS = (0, 7, 21, 42, 99)
INITIALIZATIONS = ('random', 'kmeans++')


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def _stats(values):
    values = np.asarray(values, dtype=np.float64)
    return {'mean': float(values.mean()), 'std_population': float(values.std(ddof=0)),
            'min': float(values.min()), 'max': float(values.max())}


def evaluate_cluster_grid(X, *, ks=KS, seeds=SEEDS, initializations=INITIALIZATIONS, iters=100):
    """Never retry/skip a seed. Numerical failure invalidates the whole grid.

    Keep nonconverged/degenerate runs in the log; a group is selection-eligible
    only if every declared seed converged, achieved k and has defined silhouette.
    """
    X = cluster._matrix(X)
    ks, seeds, initializations = list(ks), list(seeds), list(initializations)
    if not ks or not seeds or not initializations:
        raise ValueError('The declared grid dimensions must be nonempty.')
    for k in ks:
        cluster._integer(k, 'k', 2, len(X) - 1)
    for seed in seeds:
        cluster._integer(seed, 'seed', 0)
    cluster._integer(iters, 'iters', 1)
    if any(not isinstance(init, str) or init not in INITIALIZATIONS for init in initializations):
        raise ValueError('Unsupported initialization.')
    if any(len(set(values)) != len(values) for values in (ks, seeds, initializations)):
        raise ValueError('Grid dimensions must not repeat values.')
    results, groups = [], []
    for init in initializations:
        for k in ks:
            group_id = f'g{len(groups) + 1:03d}'
            runs = []
            for seed in seeds:
                run_id = f'r{len(results) + 1:03d}'
                labels, centers, inertia, info = cluster.kmeans(
                    X, k, seed=seed, iters=iters, init=init, empty_action='farthest',
                    return_info=True, record_history=True)
                labels, centers = np.asarray(labels), np.asarray(centers)
                if (labels.shape != (len(X),) or labels.dtype.kind not in 'iu'
                        or not np.isin(labels, range(k)).all() or centers.shape != (k, X.shape[1])
                        or not np.isfinite(centers).all() or not np.isfinite(inertia) or inertia < 0):
                    raise ValueError(f'Invalid clustering output in {run_id}.')
                effective = int(len(np.unique(labels)))
                score = cluster.silhouette(X, labels) if 2 <= effective < len(X) else None
                if score is not None and (not np.isfinite(score) or not -1 <= score <= 1):
                    raise ValueError(f'Invalid silhouette in {run_id}.')
                reasons = []
                if not info['converged']:
                    reasons.append('iteration_limit')
                if effective != k:
                    reasons.append('effective_k_mismatch')
                if score is None:
                    reasons.append('undefined_silhouette')
                row = {'run_id': run_id, 'group_id': group_id, 'init': init, 'k': int(k), 'seed': int(seed),
                       'silhouette': score, 'inertia': float(inertia), 'eligible': not reasons,
                       'ineligible_reasons': reasons, 'labels': labels.tolist(),
                       'centers': centers.tolist(), 'diagnostics': info}
                results.append(row)
                runs.append(row)
            pairwise = [{'seed_a': left['seed'], 'seed_b': right['seed'],
                         'adjusted_rand_index': cluster.adjusted_rand_index(left['labels'], right['labels'])}
                        for left, right in combinations(runs, 2)]
            groups.append({
                'group_id': group_id, 'init': init, 'k': int(k),
                'run_ids': [row['run_id'] for row in runs],
                'eligible': all(row['eligible'] for row in runs),
                'eligible_seed_count': sum(row['eligible'] for row in runs),
                'silhouette': _stats([row['silhouette'] for row in runs])
                              if all(row['silhouette'] is not None for row in runs) else None,
                'inertia': _stats([row['inertia'] for row in runs]),
                'stability': {'pairs': pairwise, 'summary': _stats([row['adjusted_rand_index'] for row in pairwise])
                              if pairwise else None},
            })
    eligible = [row for row in groups if row['eligible']]
    # max retains declared order if all three numeric keys tie.
    chosen = max(eligible, key=lambda row: (row['silhouette']['mean'],
                 -row['silhouette']['std_population'], -row['k'])) if eligible else None
    representative = min((row for row in results if chosen and row['group_id'] == chosen['group_id']),
                         key=lambda row: row['inertia'], default=None)
    return {
        'configuration': {'ks': list(map(int, ks)), 'seeds': list(map(int, seeds)),
                          'initializations': initializations, 'iters': int(iters), 'empty_action': 'farthest'},
        'run_count': len(results), 'results': results, 'groups': groups,
        'selection': {
            'scope': 'all-interaction internal scores; no holdout',
            'eligibility': 'all declared seeds converged, achieved requested k, silhouette defined',
            'primary': 'highest unrounded mean silhouette over all declared seeds',
            'secondary': 'lowest population standard deviation of silhouette',
            'ties': 'smaller k, then first declared initialization',
            'selected_group_id': chosen['group_id'] if chosen else None,
            'representative_policy': 'lowest inertia within selected group; exact ties use first declared seed',
            'representative_run_id': representative['run_id'] if representative else None,
            'refit': False,
        },
    }


def analyze_cluster_grid(data_dir='data'):
    quality = check_data(data_dir)
    report = {'schema_version': 1, 'protocol': PROTOCOL, 'ok': quality['ok'],
              'status': quality['status'], 'quality': quality, 'analysis': None}
    if not quality['ok']:
        return report
    try:
        data = load_all(data_dir)
        R = build_matrix(data['inter'], len(data['users']), len(data['items']))
        X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
        evaluated = evaluate_cluster_grid(X)
        root = Path(__file__).resolve().parent
        report['analysis'] = {
            'environment': {'python': platform.python_version(), 'numpy': np.__version__},
            'implementation_sha256': {name: hashlib.sha256(
                (root / name).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
                for name in ('cluster.py', 'cluster_grid.py', 'data.py')},
            'source_content_sha256': _fingerprint(data), 'feature_matrix_sha256': _fingerprint(X.tolist()),
            'features': {'shape': list(X.shape), 'normalization': 'R / (row_l2_norm + 1e-9), float32',
                         'scope': 'all supplied binary interactions; descriptive clustering',
                         'zero_rows': int((np.linalg.norm(X, axis=1) == 0).sum())},
            'user_ids': [f'u{i + 1:04d}' for i in range(len(X))], **evaluated,
        }
        report['status'] = 'warn'  # internal selection has no external/held-out validation
    except (OSError, UnicodeError, KeyError, ValueError, FloatingPointError) as error:
        report.update(ok=False, status='fail',
                      error=f'Cannot complete multi-seed clustering grid ({type(error).__name__}).')
    return report


def cluster_grid_markdown(report):
    lines = ['# K-Means 多种子与 k 值对照', '']
    if not report['ok'] or report['analysis'] is None:
        return '\n'.join(lines + ['实验未完整完成，不报告部分最优项。', ''])
    analysis = report['analysis']
    lines += [f"协议：{report['protocol']}；{analysis['run_count']} 次完整运行。", '',
              f"预先声明配置：{json.dumps(analysis['configuration'], ensure_ascii=False, sort_keys=True)}。", '',
              '每次拟合的标签、SSE、轮廓系数、质心和更新日志来自同一次运行，不另训一次取另一项指标。', '',
              '| 组 | 初始化 | k | 有效种子 | 轮廓均值 ± 总体标准差 | SSE 均值 | ARI 均值 |',
              '|---|---|---|---|---|---|---|']
    for row in analysis['groups']:
        score = row['silhouette']
        text = f"{score['mean']:.6f} ± {score['std_population']:.6f}" if score else '未定义'
        stability = row['stability']['summary']
        ari = f"{stability['mean']:.6f}" if stability else '种子不足两项'
        lines.append(f"| {row['group_id']} | {row['init']} | {row['k']} | "
                     f"{row['eligible_seed_count']}/{len(analysis['configuration']['seeds'])} | {text} | "
                     f"{row['inertia']['mean']:.6f} | {ari} |")
    selection = analysis['selection']
    lines += ['', '仅所有预定种子均收敛、达到请求 k 且轮廓系数有定义的组可参与选择。'
              '比较未舍入轮廓均值、较小总体标准差、较小 k，再按声明初始化顺序处理完全并列。'
              '不挑最好种子计算组分数，不丢弃失败或退化种子。', '',
              f"选定组：{selection['selected_group_id']}；代表运行：{selection['representative_run_id']}。"
              '代表运行按该组最小 SSE 选取，完全相同保留首个预定种子；不额外重训。', '',
              '## 全部运行', '',
              '| 运行 | 组 | seed | 轮廓系数 | SSE | 实际簇数 | 更新次数 | 合格 |',
              '|---|---|---|---|---|---|---|---|']
    for row in analysis['results']:
        score = f"{row['silhouette']:.6f}" if row['silhouette'] is not None else '未定义'
        lines.append(f"| {row['run_id']} | {row['group_id']} | {row['seed']} | {score} | "
                     f"{row['inertia']:.6f} | {row['diagnostics']['effective_k']} | "
                     f"{row['diagnostics']['n_iter']} | {row['eligible']} |")
    lines += ['', '## 指标与解释范围', '',
              '轮廓系数使用欧氏距离，a 为同簇其他样本的平均距离，b 为到其他各簇平均距离的最小值；'
              '逐点取 (b-a)/max(a,b) 再按样本平均。单点簇及 a=b=0 记 0；'
              '实际簇数不在 2..n-1 的分区未定义，JSON 记 null，不伪造为 0。', '',
              '同一初始化/k 下五个种子的全部十对分配计算调整兰德指数（ARI）。'
              '它不受簇编号交换影响，1 为分区完全一致，接近 0 为随机基准，可为负数。'
              '所有标准差为总体标准差 ddof=0；五个固定种子不是独立数据集或置信区间。', '',
              'JSON 保留全部标签、质心、逐次恢复及初始化/每次更新后的 SSE，'
              '可据 iteration 绘制收敛轨迹；日志不用于早停或选检查点，最终模型以分配稳定或预算停止。', '',
              '数据为全量 320×60 二值交互的固定行归一化特征，含零交互用户，不删除或额外标准化。'
              '选参分数是同一数据上的内部指标，不能称为留出性能或业务效果改进；'
              '种子间一致不证明分群有语义价值。历史报告和六张 CSV 保持不变。'
              '用户画像、分群解释和曲线展示留待下一项工作。', '']
    return '\n'.join(lines)
