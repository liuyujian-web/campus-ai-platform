"""Fixed-seed initialization diagnostic; no cluster-count or seed selection."""
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from ml.cluster import initialize_centroids, kmeans
from ml.data import build_matrix, load_all
from ml.quality import check_data


PROTOCOL = 'kmeans_initialization_diagnostic_v1'


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def analyze_cluster_initialization(data_dir='data'):
    quality = check_data(data_dir)
    report = {'schema_version': 1, 'protocol': PROTOCOL, 'ok': quality['ok'],
              'status': quality['status'], 'quality': quality, 'analysis': None}
    if not quality['ok']:
        return report
    try:
        data = load_all(data_dir)
        R = build_matrix(data['inter'], len(data['users']), len(data['items']))
        # Same all-interaction features as the existing clustering entry point.
        X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
        results = []
        for init in ('random', 'kmeans++'):
            initial = initialize_centroids(X, 2, seed=42, init=init)
            initial_inertia = float(((X.astype(np.float64)[:, None, :] - initial) ** 2)
                                    .sum(axis=2).min(axis=1).sum())
            # Keep the original v1 policy explicit; recovery has its own report.
            labels, centers, inertia = kmeans(X, 2, seed=42, iters=100, init=init, empty_action='keep')
            sizes = np.bincount(labels, minlength=2).tolist()
            results.append({
                'init': init, 'initial_centers': initial.tolist(), 'initial_inertia': initial_inertia,
                'centers': centers.tolist(), 'inertia': inertia, 'cluster_sizes': sizes,
                'empty_clusters': [i for i, size in enumerate(sizes) if size == 0],
                'assignments': [{'user_id': f'u{i + 1:04d}', 'cluster': int(label)}
                                for i, label in enumerate(labels)],
            })
        root = Path(__file__).resolve().parent
        report['analysis'] = {
            'environment': {'python': platform.python_version(), 'numpy': np.__version__},
            'implementation_sha256': {name: hashlib.sha256(
                (root / name).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
                for name in ('cluster.py', 'data.py', 'cluster_initialization.py')},
            'source_content_sha256': _fingerprint(data), 'feature_matrix_sha256': _fingerprint(X.tolist()),
            'features': {'shape': list(X.shape), 'binary_interactions': True,
                         'normalization': 'R / (row_l2_norm + 1e-9), float32',
                         'scope': 'all supplied interactions; descriptive clustering, no holdout',
                         'zero_rows': int((np.linalg.norm(X, axis=1) == 0).sum())},
            'configuration': {'k': 2, 'seed': 42, 'iters': 100,
                              'initializations': ['random', 'kmeans++'], 'selection': False},
            'results': results,
        }
        report['status'] = 'warn'
    except (OSError, UnicodeError, KeyError, ValueError, FloatingPointError) as error:
        report.update(ok=False, status='fail',
                      error=f'Cannot complete initialization diagnostic ({type(error).__name__}).')
    return report


def cluster_initialization_markdown(report):
    lines = ['# K-Means 初始化诊断', '']
    if not report['ok'] or report['analysis'] is None:
        return '\n'.join(lines + ['诊断未完整完成，不报告部分结果。', ''])
    analysis = report['analysis']
    lines += [f"协议：{report['protocol']}；固定 k=2、seed=42、最多 100 次更新。", '',
              f"特征矩阵 {analysis['features']['shape']}；二值全量交互按行 L2 范数加 1e-9 归一化，"
              f"含 {analysis['features']['zero_rows']} 个全零用户。", '',
              '| 初始化 | 初始 SSE | 最终 SSE | 簇大小 | 空簇编号 |', '|---|---|---|---|---|']
    for row in analysis['results']:
        lines.append(f"| {row['init']} | {row['initial_inertia']:.6f} | {row['inertia']:.6f} | "
                     f"{row['cluster_sizes']} | {row['empty_clusters']} |")
    lines += ['', 'SSE 为所有样本到所属质心的平方距离之和；JSON 保留未舍入值、初始/最终质心及用户簇编号。', '',
              'random 从不同样本行索引均匀无放回抽样；默认行为保持此模式。'
              'kmeans++ 首个样本均匀抽取，后续按到已有质心的最小平方距离采样。'
              '距离全零时按原始行序选首个未选索引，不额外消耗随机数；不同索引不保证数值不同。', '',
              '修正旧版初始全零标签导致 k=1 提前退出的问题，第一次总会完成分配与均值更新。'
              '最终标签重新分配到返回质心，距离相同选首个质心；达到迭代上限不表示收敛。', '',
              '仅对固定的两个初始化策略各运行一次，无参数、种子或 k 的自动选择。'
              '这是全量交互上的描述性诊断，非留出性能；单次结果不能证明任一初始化通常更优。', '',
              '本 v1 初始化诊断显式使用 keep 策略，空簇保留旧质心；'
              'farthest 恢复与退化输入诊断另见 cluster_empty 报告。'
              '多种子稳定性、轮廓系数校验及用户分群解释留待后续工作。'
              '原始六表和历史 cluster 报告保持不变，新结果不覆盖教师基线。', '']
    return '\n'.join(lines)
