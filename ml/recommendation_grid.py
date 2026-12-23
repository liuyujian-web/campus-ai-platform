"""Declared recommender grid with training-only fitting and validation selection."""
import hashlib
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from ml.data import build_matrix, load_all, social_edges
from ml.quality import check_data
from ml.ranking import RANKING_PROTOCOL, evaluate_ranking
from ml.recommend import Popularity, ItemKNN, MF, SocialMF
from ml.train import _leave_out


PROTOCOL = 'recommendation_validation_grid_v1'
MODELS = {'popularity': Popularity, 'itemknn': ItemKNN, 'mf': MF, 'socialmf': SocialMF}
K, COLD_THRESHOLD = 10, 3
VALIDATION_SEED = 2027


class CandidateFailure(ValueError):
    def __init__(self, candidate_id):
        self.candidate_id = candidate_id
        super().__init__(f'Candidate {candidate_id} failed; no partial selection.')


def recommendation_candidates():
    """Fresh fixed configurations; no result-based expansion or seed search."""
    specs = [('popularity', {})]
    specs += [('itemknn', {'topk': topk}) for topk in (10, 30, 60)]
    base = [{'k': k, 'lr': lr, 'lam': lam, 'epochs': 40, 'seed': 42}
            for k, lr, lam in product((8, 16), (.005, .01), (.01, .05))]
    specs += [('mf', dict(params)) for params in base]
    specs += [('socialmf', {**params, 'alpha': alpha}) for params in base for alpha in (0., .3, .6)]
    return [{'candidate_id': f'c{i:03d}', 'model': model, 'params': params}
            for i, (model, params) in enumerate(specs, 1)]


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def recommendation_split(R):
    """Keep historical seed42 holdout; split its complement for validation."""
    development, historical = _leave_out(R, ratio=.2, seed=42)
    training, validation = _leave_out(development, ratio=.2, seed=VALIDATION_SEED)
    return training, validation, historical


def _validate_partitions(training, validation, W):
    # Same binary/disjoint/shape contract as ranking, before any model fitting.
    audit = evaluate_ranking(training, validation, np.zeros_like(training, dtype=float), K,
                             cold_threshold=COLD_THRESHOLD)
    if not audit['overall']['eligible_users']:
        raise ValueError('Validation needs heldout-positive users before grid fitting.')
    W = np.asarray(W)
    if (W.shape != (len(training), len(training)) or W.dtype.kind not in 'iuf'
            or not np.isfinite(W).all() or (W < 0).any()):
        raise ValueError('Graph must be a finite nonnegative user-by-user numeric matrix.')


def _rank(row):
    overall = row['validation']['overall']
    return overall['precision_at_k'], overall['recall_macro']


def evaluate_recommendation_grid(training, validation, W):
    """No test argument, no refit, fixed 36 fits; any failure invalidates the grid.

    Score() receives only training history. Validation labels are used solely
    by the ranking evaluator. Candidates include all nontraining catalog items,
    including unlabeled historical-holdout items; their labels are not consumed.
    """
    training, validation, W = map(np.asarray, (training, validation, W))
    _validate_partitions(training, validation, W)
    results, by_model = [], {}
    for candidate in recommendation_candidates():
        try:
            model = MODELS[candidate['model']](**candidate['params'])
            if candidate['model'] == 'socialmf':
                model.fit(training, W)
            else:
                model.fit(training)
            scores = model.score(training)
            evaluation = evaluate_ranking(training, validation, scores, K, cold_threshold=COLD_THRESHOLD)
            overall = evaluation['overall']
            if any(overall[key] is None or not np.isfinite(overall[key]) or not 0 <= overall[key] <= 1
                   for key in ('precision_at_k', 'recall_macro', 'recall_micro')):
                raise ValueError('Invalid validation metrics.')
            row = {
                **candidate, 'optimizer': getattr(model, 'optimizer_version_', None),
                'score_sha256': _fingerprint(np.asarray(scores).tolist()),
                'validation': {'overall': overall, 'cohorts': evaluation['cohorts'],
                               'user_hits': [r['hits'] for r in evaluation['users']],
                               'top_indices_sha256': _fingerprint([r['top_indices'] for r in evaluation['users']])},
            }
        except (ValueError, FloatingPointError) as error:
            raise CandidateFailure(candidate['candidate_id']) from error
        results.append(row)
        name = candidate['model']
        if name not in by_model or _rank(row) > _rank(by_model[name]):
            by_model[name] = row
    if not results:
        raise ValueError('Candidate grid must not be empty.')
    chosen = max(results, key=_rank)
    return {
        'candidate_count': len(results), 'results': results,
        'selection': {
            'scope': 'validation only', 'primary': 'unrounded eligible-user fixed-K precision_at_k',
            'secondary': 'unrounded eligible-user recall_macro', 'ties': 'first declared candidate',
            'selected_candidate_id': chosen['candidate_id'],
            'selected_by_model': {name: row['candidate_id'] for name, row in by_model.items()},
            'tied_candidate_ids': [r['candidate_id'] for r in results if _rank(r) == _rank(chosen)],
            'refit': False, 'historical_holdout_evaluated': False, 'new_independent_final_test_available': False,
        },
    }


def analyze_recommendation_grid(data_dir='data'):
    quality = check_data(data_dir)
    report = {'schema_version': 1, 'protocol': PROTOCOL, 'ok': quality['ok'],
              'status': quality['status'], 'quality': quality, 'analysis': None}
    if not quality['ok']:
        return report
    try:
        data = load_all(data_dir)
        R = build_matrix(data['inter'], len(data['users']), len(data['items']))
        training, validation, historical = recommendation_split(R)
        matrices = {'train': training, 'validation': validation, 'historical_holdout': historical}
        for matrix in matrices.values():
            if matrix.shape != R.shape or not np.isin(matrix, (0, 1)).all():
                raise ValueError('Invalid split matrices.')
        if not np.array_equal(training + validation + historical, R):
            raise ValueError('Split must conserve all observed pairs with no overlap.')
        W = np.zeros((len(R), len(R)), dtype=np.float32)
        for i, j, weight in social_edges(data['social'], len(R)):
            W[i, j] = W[j, i] = weight
        np.fill_diagonal(W, 0.)
        grid = evaluate_recommendation_grid(training, validation, W)
        root = Path(__file__).resolve().parent
        split = {
            'shape': list(R.shape), 'historical_holdout_seed': 42, 'validation_seed': VALIDATION_SEED,
            'ratio_each_stage': .2,
            'policy': 'each stage per user: degree<2 all retained; otherwise max(1,floor(degree*0.2)) held out',
            'partitions': {name: {
                'pairs': int(matrix.sum()), 'positive_users': int((matrix.sum(axis=1) > 0).sum()),
                'matrix_sha256': _fingerprint(matrix.tolist()),
                'indices_by_user': [np.flatnonzero(row).tolist() for row in matrix],
            } for name, matrix in matrices.items()},
            'pairwise_overlapping_pairs': {
                'train_validation': int(((training > 0) & (validation > 0)).sum()),
                'train_historical': int(((training > 0) & (historical > 0)).sum()),
                'validation_historical': int(((validation > 0) & (historical > 0)).sum()),
            },
            'catalog_policy': 'all canonical items; nontraining items are candidates, no negative sampling',
            'training_user_degrees': training.sum(axis=1).astype(int).tolist(),
            'validation_user_degrees': validation.sum(axis=1).astype(int).tolist(),
        }
        analysis = {
            **grid, 'ranking_protocol': RANKING_PROTOCOL, 'k': K, 'cold_threshold': COLD_THRESHOLD,
            'split': split,
            'users': sorted(row['user_id'] for row in data['users']),
            'items': sorted(row['item_id'] for row in data['items']),
            'environment': {'python': platform.python_version(), 'numpy': np.__version__},
            'implementation_sha256': {name: hashlib.sha256(
                (root / name).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
                for name in ('recommendation_grid.py', 'recommend.py', 'ranking.py', 'data.py', 'train.py')},
            'source_content_sha256': _fingerprint(data),
            'graph': {'source': 'unchanged CSV symmetric float32 affinities; no interaction-derived edges',
                      'unordered_edges': int(np.count_nonzero(np.triu(W, 1))),
                      'matrix_sha256': _fingerprint(W.tolist())},
            'budget': {'popularity': 1, 'itemknn': 3, 'mf': 8, 'socialmf': 24,
                       'mf_social_core_grid': 'k={8,16}, lr={0.005,0.01}, lam={0.01,0.05}, epochs=40, seed=42',
                       'social_alphas': [0., .3, .6],
                       'interpretation': 'same core grid per alpha; unequal family trial counts and runtime, not equal tuning budgets'},
        }
        report.update(status='warn', analysis=analysis)
    except (OSError, UnicodeError, KeyError, ValueError, FloatingPointError) as error:
        report.update(ok=False, status='fail', analysis=None,
                      error=f'Cannot complete recommendation grid ({type(error).__name__}).')
        if isinstance(error, CandidateFailure):
            report['failed_candidate_id'] = error.candidate_id
    return report


def recommendation_grid_markdown(report):
    lines = ['# 推荐固定参数网格：仅验证集选参', '']
    if not report['ok'] or report['analysis'] is None:
        return '\n'.join(lines + ['网格未完整完成，不报告部分成绩或选定项。', ''])
    a = report['analysis']
    parts, selection = a['split']['partitions'], a['selection']
    by_id = {row['candidate_id']: row for row in a['results']}
    lines += [f"协议：{report['protocol']}；指标：{a['ranking_protocol']}。", '',
              f"训练 {parts['train']['pairs']} 对、验证 {parts['validation']['pairs']} 对、"
              f"历史留出 {parts['historical_holdout']['pairs']} 对；两两交集为零。历史留出仅核对划分，不按其标签计算指标。", '',
              '先沿用 seed=42 的每用户20%历史留出，再从剩余交互用 seed=2027 划出20%验证；'
              '每阶段度数<2全保留，否则留出 max(1,floor(度数*0.2))。完整编号清单保存在JSON。', '',
              '训练正样本是唯一的热门度、相似度和因子拟合输入；评分也只接收训练矩阵。'
              '全部未训练物品均为候选，包含未标注的历史留出物品，但不读取其标签来评分或选参。'
              '并列按物品列编号升序；K=10，仅有验证正样本的用户进入均值。', '',
              '固定1个Popularity、3个ItemKNN(topk=10/30/60)、8个MF及24个SocialMF。'
              '因子核心网格为k=8/16、lr=0.005/0.01、lam=0.01/0.05，固定40轮、seed=42；'
              '每个核心配置另跑SocialMF alpha=0/0.3/0.6。各alpha共用相同核心预算；'
              '模型族总试验数和耗时不相等，不称为相同调参预算下的算法优劣比较。', '',
              '只按未舍入验证P@10、宏R@10依次比较，完全相同保留预先声明的首项。'
              '不按冷启动子集、耗时、测试指标或训练损失选参，不更换种子、早停、挑检查点或合并重训。', '',
              f"验证集选定：{selection['selected_candidate_id']}；并列项：{', '.join(selection['tied_candidate_ids'])}。", '',
              '## 各模型族选定配置', '',
              '| 候选 | 模型 | 参数 | 验证 P@10 | 验证宏 R@10 | 验证微 R@10 |',
              '|---|---|---|---|---|---|']
    def table(row):
        metrics = row['validation']['overall']
        params = json.dumps(row['params'], ensure_ascii=False, sort_keys=True)
        return (f"| {row['candidate_id']} | {row['model']} | {params} | {metrics['precision_at_k']:.6f} | "
                f"{metrics['recall_macro']:.6f} | {metrics['recall_micro']:.6f} |")
    for name in ('popularity', 'itemknn', 'mf', 'socialmf'):
        lines.append(table(by_id[selection['selected_by_model'][name]]))
    lines += ['', '## 全部候选（声明顺序）', '',
              '| 候选 | 模型 | 参数 | 验证 P@10 | 验证宏 R@10 | 验证微 R@10 |',
              '|---|---|---|---|---|---|']
    lines += [table(row) for row in a['results']]
    lines += ['', '## 复核与限制', '',
              'JSON保留全部未舍入总体/分层指标、每用户命中数、评分及Top-K清单指纹、'
              '交互划分清单、输入/图/实现/环境指纹和完整选择规则。候选失败则整轮失败，不静默跳过。', '',
              'zero/sparse/warm按训练度数0/1–2/至少3分组，cold合并前两组；空可评组记null。'
              '分层指标只作诊断，不参与本轮选择；本项不新建模拟零历史搜索场景。', '',
              '验证最优值存在选择偏差，不能当作最终测试成绩；完全并列也不表示首项更优。'
              '原970对留出已有历史评价，本次仅核对划分而不再评分，不能称为新的独立最终测试。'
              '新最终数据仍需独立收集；更换随机划分不能消除历史使用。', '',
              '同一合成数据上的单次划分/单种子搜索不证明显著性、因果社交增益或真实业务效果。'
              '固定CSV社交图没有时间可靠性审查；未观测不等于不喜欢。'
              '原始六表、旧推荐评价、冻结网格及全部训练快照保持原样。', '']
    return '\n'.join(lines)
