"""Explain the frozen representative partition using observed binary pairs."""
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from ml import cluster
from ml.cluster_grid import _fingerprint
from ml.cluster_snapshot import validate_cluster_snapshot
from ml.data import build_matrix, load_all
from ml.quality import check_data


FROZEN_INPUT = Path(__file__).resolve().parents[1] / 'reports/cluster_grid.json'
PROTOCOL = 'frozen_cluster_profiles_v1'
DISPLAY_TOLERANCE = 1e-8  # presentation only; row normalization was float32


def profile_partition(R, X, labels, centers, user_ids, items):
    """Rates are distinct binary pairs, never event counts or latent labels."""
    R, X, labels, centers = map(np.asarray, (R, X, labels, centers))
    n, width = R.shape
    if (R.ndim != 2 or X.shape != R.shape or not np.isin(R, (0, 1)).all()
            or labels.shape != (n,) or labels.dtype.kind not in 'iu'
            or centers.ndim != 2 or centers.shape[1] != width
            or not np.isin(labels, range(len(centers))).all()
            or not np.isfinite(X).all() or not np.isfinite(centers).all()
            or len(user_ids) != n or len(set(user_ids)) != n or len(items) != width
            or len({item['item_id'] for item in items}) != width):
        raise ValueError('Expected aligned binary interactions and a valid frozen partition.')
    if not np.allclose(X, R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9), rtol=1e-6, atol=1e-8):
        raise ValueError('Profile features must use the declared row normalization.')
    distances = cluster._squared_distances(X.astype(float), centers)
    if not np.array_equal(labels, distances.argmin(axis=1)):
        raise ValueError('Stored labels must be nearest-center assignments.')
    scores = cluster.silhouette_samples(X, labels)
    degrees = R.sum(axis=1).astype(int)
    categories = sorted({item['category'] for item in items})
    global_pairs = int(R.sum())
    global_item_users = R.sum(axis=0).astype(int)
    profiles = []
    for label in range(len(centers)):
        indices = np.flatnonzero(labels == label)
        if len(indices) == 0:
            raise ValueError('Cannot profile an empty selected cluster.')
        if not np.allclose(centers[label], X[indices].mean(axis=0), rtol=1e-12, atol=1e-12):
            raise ValueError('Selected converged centers must equal member means.')
        member_pairs = int(R[indices].sum())
        category_rows = []
        for category in categories:
            columns = [i for i, item in enumerate(items) if item['category'] == category]
            values = R[np.ix_(indices, columns)]
            pairs = int(values.sum())
            total = int(R[:, columns].sum())
            share = pairs / member_pairs if member_pairs else None
            base_share = total / global_pairs if global_pairs else None
            category_rows.append({
                'category': category, 'item_count': len(columns), 'distinct_pairs': pairs,
                'pair_share': share, 'global_pair_share': base_share,
                'share_difference': share - base_share if share is not None and base_share is not None else None,
                'users_with_category': int((values.sum(axis=1) > 0).sum()),
                'user_coverage': float((values.sum(axis=1) > 0).mean()),
            })
        item_rows = []
        for column, item in enumerate(items):
            count = int(R[indices, column].sum())
            item_rows.append({'item_id': item['item_id'], 'category': item['category'],
                              'centroid_weight': float(centers[label, column]),
                              'users': count, 'user_coverage': count / len(indices),
                              'global_users': int(global_item_users[column]),
                              'global_user_coverage': int(global_item_users[column]) / n})
        item_rows.sort(key=lambda row: (-row['centroid_weight'], row['item_id']))
        boundary = sorted(indices, key=lambda i: (scores[i], user_ids[i]))[:5]
        own_degree = degrees[indices]
        profiles.append({
            'cluster': label, 'users': len(indices), 'user_share': len(indices) / n,
            'user_ids': [user_ids[i] for i in indices],
            'zero_interaction_user_ids': [user_ids[i] for i in indices if degrees[i] == 0],
            'distinct_pairs': member_pairs,
            'items_per_user': {'mean': float(own_degree.mean()), 'median': float(np.median(own_degree)),
                               'min': int(own_degree.min()), 'max': int(own_degree.max())},
            'silhouette': {'mean': float(scores[indices].mean()), 'min': float(scores[indices].min()),
                           'max': float(scores[indices].max()), 'negative_users': int((scores[indices] < 0).sum()),
                           'below_negative_tolerance_users': int((scores[indices] < -DISPLAY_TOLERANCE).sum()),
                           'near_zero_users': int((np.abs(scores[indices]) <= DISPLAY_TOLERANCE).sum())},
            'categories': category_rows, 'items_by_centroid_weight': item_rows,
            'lowest_silhouette_users': [{'user_id': user_ids[i], 'silhouette': float(scores[i]),
                                         'distinct_items': int(degrees[i]),
                                         'squared_distances': distances[i].tolist()} for i in boundary],
        })
    return {'users': n, 'items': width, 'distinct_pairs': global_pairs,
            'zero_interaction_users': int((degrees == 0).sum()), 'clusters': profiles}


def analyze_cluster_profiles(data_dir='data', *, frozen_path=FROZEN_INPUT):
    quality = check_data(data_dir)
    report = {'schema_version': 1, 'protocol': PROTOCOL, 'ok': quality['ok'],
              'status': quality['status'], 'quality': quality, 'analysis': None}
    if not quality['ok']:
        return report
    try:
        frozen = json.loads(Path(frozen_path).read_text(encoding='utf-8'))
        analysis = validate_cluster_snapshot(frozen)
        data = load_all(data_dir)
        root = Path(__file__).resolve().parent
        expected_code = {name: hashlib.sha256((root / name).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
                         for name in ('cluster.py', 'cluster_grid.py', 'data.py')}
        if (analysis['implementation_sha256'] != expected_code
                or analysis['source_content_sha256'] != _fingerprint(data)
                or analysis['environment'] != {'python': platform.python_version(), 'numpy': np.__version__}):
            raise ValueError('Frozen data, code or numerical environment does not match.')
        R = build_matrix(data['inter'], len(data['users']), len(data['items']))
        X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
        if (analysis['feature_matrix_sha256'] != _fingerprint(X.tolist())
                or analysis['features']['shape'] != list(X.shape)):
            raise ValueError('Frozen features do not reproduce.')
        run = next((row for row in analysis['results'] if row['run_id'] ==
                    analysis['selection']['representative_run_id']), None)
        if run is None or not run['eligible']:
            raise ValueError('Frozen grid has no eligible representative.')
        # Recalculate final scores and assignments from saved centers; never fit.
        labels, centers = np.array(run['labels']), np.array(run['centers'])
        distances = cluster._squared_distances(X.astype(float), centers)
        inertia = float(distances[np.arange(len(X)), labels].sum())
        if (not np.isclose(inertia, run['inertia'], rtol=1e-12, atol=1e-12)
                or cluster.silhouette(X, labels) != run['silhouette']):
            raise ValueError('Representative metrics do not reproduce.')
        items = sorted(data['items'], key=lambda row: row['item_id'])
        profiles = profile_partition(R, X.astype(float), labels, centers, analysis['user_ids'], items)
        report['analysis'] = {
            'frozen_grid_sha256': _fingerprint(frozen), 'source_content_sha256': _fingerprint(data),
            'environment': analysis['environment'],
            'implementation_sha256': {name: hashlib.sha256(
                (root / name).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
                for name in ('cluster_profiles.py', 'cluster_snapshot.py')},
            'selection': analysis['selection'],
            'representative': {key: run[key] for key in ('run_id', 'group_id', 'init', 'k', 'seed', 'silhouette', 'inertia')},
            'scope': 'descriptive analysis of frozen all-interaction partition; no fit or reselection',
            'definitions': {'category_share': 'cluster distinct user-item pairs in category / all cluster pairs',
                            'category_baseline': 'all users category pairs / all user-item pairs',
                            'item_coverage': 'users with binary item interaction / users in cluster',
                            'ranking': 'descending normalized centroid weight; ties by item_id',
                            'silhouette_display_tolerance': DISPLAY_TOLERANCE,
                            'metadata': 'item.category is joined after clustering; user attributes are unused'},
            **profiles,
        }
        report['status'] = 'warn'
    except (OSError, UnicodeError, KeyError, TypeError, ValueError, IndexError, FloatingPointError) as error:
        report.update(ok=False, status='fail',
                      error=f'Cannot analyze frozen clusters ({type(error).__name__}).')
    return report


def cluster_profiles_markdown(report):
    lines = ['# 冻结用户分群分析', '']
    if not report['ok'] or report['analysis'] is None:
        return '\n'.join(lines + ['分析未完整完成，不报告部分画像。', ''])
    analysis = report['analysis']
    run = analysis['representative']
    lines += [f"固定采用网格已选代表 {run['run_id']}（{run['init']}、k={run['k']}、seed={run['seed']}），"
              '只复核保存的质心、分配和指标，不拟合、不重新选择。', '',
              f"共 {analysis['users']} 位用户、{analysis['items']} 个物品、"
              f"{analysis['distinct_pairs']} 对去重二值交互，含 {analysis['zero_interaction_users']} 位零交互用户。", '',
              '| 簇 | 人数 | 人均不同物品 | 轮廓均值 | 轮廓低于 -1e-8 人数 | 零交互人数 |', '|---|---|---|---|---|---|']
    for row in analysis['clusters']:
        lines.append(f"| {row['cluster']} | {row['users']} | {row['items_per_user']['mean']:.6f} | "
                     f"{row['silhouette']['mean']:.6f} | {row['silhouette']['below_negative_tolerance_users']} | "
                     f"{len(row['zero_interaction_user_ids'])} |")
    for row in analysis['clusters']:
        lines += ['', f"## 簇 {row['cluster']} 的观察依据", '',
                  '| 内容类别 | 去重交互对 | 簇内占比 | 全局占比 | 差值（百分点） | 用户覆盖率 |',
                  '|---|---|---|---|---|---|']
        for category in row['categories']:
            def percent(value):
                return f'{100 * value:.3f}' if value is not None else '未定义'
            lines.append(f"| {category['category']} | {category['distinct_pairs']} | "
                         f"{percent(category['pair_share'])}% | {percent(category['global_pair_share'])}% | "
                         f"{percent(category['share_difference'])} | {percent(category['user_coverage'])}% |")
        lines += ['', '占比的分母为该簇全部去重用户-物品对；覆盖率的分母为该簇人数。'
                  '同一用户可以覆盖多个类别，因此各类别覆盖率不要求相加为 100%。', '',
                  '按归一化质心权重排序的前五个物品（完全相同按 item_id）：', '',
                  '| 物品 | 类别 | 质心权重 | 簇内交互人数 | 簇内覆盖率 | 全局覆盖率 |',
                  '|---|---|---|---|---|---|']
        for item in row['items_by_centroid_weight'][:5]:
            lines.append(f"| {item['item_id']} | {item['category']} | {item['centroid_weight']:.6f} | "
                         f"{item['users']} | {100 * item['user_coverage']:.3f}% | {100 * item['global_user_coverage']:.3f}% |")
        lines += ['', '轮廓最低的最多五位用户（按分数、用户编号排序，仅供边界复核）：', '',
                  '| 用户 | 轮廓系数 | 不同物品数 | 到各质心平方距离 |', '|---|---|---|---|']
        for user in row['lowest_silhouette_users']:
            displayed = 0. if abs(user['silhouette']) <= DISPLAY_TOLERANCE else user['silhouette']
            lines.append(f"| {user['user_id']} | {displayed:.6f} | {user['distinct_items']} | "
                         f"{[round(value, 6) for value in user['squared_distances']]} |")
        if row['zero_interaction_user_ids']:
            lines += ['', '零交互用户：' + ', '.join(row['zero_interaction_user_ids']) + '。'
                      '其分配来自零向量到质心的距离，缺乏兴趣证据，不能用于个性化画像。']
    lines += ['', '## 使用与局限', '',
              '行归一化使用 float32，零交互用户的距离也可能有微小数值差异。'
              '表格把绝对值不超过 1e-8 的轮廓系数显示为 0，并单独统计低于 -1e-8 的人数，'
              '避免将浮点舍入残差解释为负轮廓证据。JSON 保留原始值、严格小于 0 的人数及近零人数；'
              '该展示阈值不参与训练、选参或改写冻结指标。', '',
              '簇编号只是当前运行的编号，不赋予“学霸”“高价值”等人群标签。'
              '类别仅在聚类后关联 items.csv，用户年龄、学院、设备和生成器 group_id 未用于特征或解释。', '',
              '质心是归一化二值交互向量的均值，权重既不是概率，也不等于原始物品覆盖率。'
              '类别占比按交互对计权，交互物品多的用户贡献更多；不是每位用户等权的偏好调查。'
              '点击/收藏等行为已二值化，不能推断喜欢程度、因果或未来行为；噪声标记未用于删行。', '',
              '画像和指标都使用拟合时的同一全量数据，只描述已观察分区，不能当作外部验证、'
              '因果解释或推荐增益。稳定的簇也可能不具业务意义，需要独立用户反馈与留出实验。', '',
              'JSON 保留所有成员编号、全部物品权重、完整类别分解、未舍入值和输入/实现指纹。'
              '冻结指纹提供一致性核对，不是报告真实性签名；应使用已审阅并纳入版本控制的网格。'
              '原始数据和旧报告保持不变。', '']
    return '\n'.join(lines)
