"""Fixed recommender comparison and explicit simulated zero-history evaluation."""
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from ml.data import build_matrix, load_all, social_edges
from ml.quality import check_data
from ml.ranking import RANKING_PROTOCOL, evaluate_ranking
from ml.recommend import MF, SocialMF, Popularity, ItemKNN
from ml.train import _leave_out


PROTOCOL = 'fixed_recommenders_sparse_and_simulated_zero_history_v1'
CONFIG = {'k': 16, 'epochs': 40, 'lr': .01, 'lam': .05, 'seed': 42}
K, COLD_THRESHOLD, COLD_SEED, COLD_USERS = 10, 3, 2026, 20


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def evaluation_scenarios(R):
    """Choose cold users from positive TRAIN rows only, without heldout labels.

    Their entire observed history becomes heldout in the second scenario.
    The first split is unchanged; selected users differ only by fixed RNG.
    """
    training, heldout = _leave_out(R, ratio=.2, seed=42)
    eligible = np.flatnonzero((training > 0).sum(axis=1) > 0)
    selected = np.sort(np.random.default_rng(COLD_SEED).choice(
        eligible, size=min(COLD_USERS, len(eligible)), replace=False))
    zero_train, zero_test = training.copy(), heldout.copy()
    zero_train[selected] = 0
    zero_test[selected] = R[selected]
    return [('observed_holdout', training, heldout, []),
            ('simulated_zero_history', zero_train, zero_test, selected.tolist())]


def _models():
    # Declared defaults, no validation/test search, no result-based ordering.
    return [('popularity', Popularity(), {}), ('itemknn', ItemKNN(topk=30), {'topk': 30}),
            ('mf', MF(**CONFIG), dict(CONFIG)),
            ('socialmf', SocialMF(**CONFIG, alpha=.6), {**CONFIG, 'alpha': .6})]


def analyze_recommendations(data_dir='data'):
    quality = check_data(data_dir)
    report = {'schema_version': 1, 'protocol': PROTOCOL, 'ok': quality['ok'],
              'status': quality['status'], 'quality': quality, 'analysis': None}
    if not quality['ok']:
        return report
    try:
        data = load_all(data_dir)
        R = build_matrix(data['inter'], len(data['users']), len(data['items']))
        users = [row['user_id'] for row in data['users']]
        items = [row['item_id'] for row in data['items']]
        # Matrix builders use canonical numeric IDs, independent of CSV row order.
        users, items = sorted(users), sorted(items)
        W = np.zeros((len(R), len(R)), dtype=np.float32)
        for i, j, weight in social_edges(data['social'], len(R)):
            W[i, j] = W[j, i] = weight
        np.fill_diagonal(W, 0.)
        scenarios = []
        for name, training, heldout, selected in evaluation_scenarios(R):
            runs = []
            for model_name, model, configuration in _models():
                if model_name == 'socialmf':
                    model.fit(training, W)
                else:
                    model.fit(training)
                scores = model.score(training)
                evaluation = evaluate_ranking(training, heldout, scores, K, cold_threshold=COLD_THRESHOLD)
                runs.append({'name': model_name, 'configuration': configuration,
                             'optimizer': getattr(model, 'optimizer_version_', None),
                             'score_sha256': _fingerprint(scores.tolist()), 'evaluation': evaluation})
            scenarios.append({
                'name': name, 'training_pairs': int(training.sum()), 'heldout_pairs': int(heldout.sum()),
                'overlapping_pairs': int(((training > 0) & (heldout > 0)).sum()),
                'training_matrix_sha256': _fingerprint(training.tolist()),
                'heldout_matrix_sha256': _fingerprint(heldout.tolist()),
                'selected_zero_history_users': [users[i] for i in selected],
                'training_item_degrees': training.sum(axis=0).astype(int).tolist(),
                'heldout_indices_by_user': [np.flatnonzero(row).tolist() for row in heldout],
                'training_indices_by_user': [np.flatnonzero(row).tolist() for row in training],
                'runs': runs,
            })
        root = Path(__file__).resolve().parent
        analysis = {
            'scope': 'fixed-configuration evaluation, not hyperparameter selection or a new independent final test',
            'ranking_protocol': RANKING_PROTOCOL, 'k': K, 'cold_threshold': COLD_THRESHOLD,
            'selection': {'method': 'fixed RNG sample from positive training-degree users only',
                          'seed': COLD_SEED, 'requested_users': COLD_USERS,
                          'zero_history_target': 'all observed items of selected users',
                          'source': 'same full-catalog synthetic data, transductive CSV social graph'},
            'ranking_rules': {'candidates': 'entire item catalog excluding training positives; no negative sampling',
                              'ties': 'score descending then canonical item column ascending',
                              'eligible': 'at least one heldout positive',
                              'precision': 'hits / requested K, averaged over eligible users',
                              'short_lists': 'missing slots count as misses; available precision reported separately',
                              'recall_macro': 'mean per-user hits / heldout positives',
                              'recall_micro': 'total hits / total heldout positives',
                              'undefined': 'null, including empty eligible cold cohorts',
                              'cohorts': 'zero=0, sparse=1..threshold-1, warm>=threshold; cold=zero+sparse'},
            'environment': {'python': platform.python_version(), 'numpy': np.__version__},
            'implementation_sha256': {name: hashlib.sha256(
                (root / name).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
                for name in ('recommend.py', 'ranking.py', 'recommendation_report.py', 'data.py', 'train.py')},
            'source_content_sha256': _fingerprint(data), 'users': users, 'items': items,
            'graph': {'source': 'CSV symmetric float32 weights, unchanged across scenarios',
                      'matrix_sha256': _fingerprint(W.tolist()),
                      'unordered_edges': int(np.count_nonzero(np.triu(W, 1)))},
            'scenarios': scenarios,
        }
        report.update(status='warn', analysis=analysis)
    except (OSError, UnicodeError, KeyError, ValueError, FloatingPointError) as error:
        report.update(ok=False, status='fail', analysis=None,
                      error=f'Cannot complete recommendation evaluation ({type(error).__name__}).')
    return report


def recommendation_markdown(report):
    lines = ['# 固定推荐算法与冷启动分层评价', '']
    if not report['ok'] or report['analysis'] is None:
        return '\n'.join(lines + ['评价未完整完成，不报告部分成绩。', ''])
    a = report['analysis']
    lines += [f"协议：{report['protocol']}；指标：{a['ranking_protocol']}。", '',
              'K=10，候选为全部物品减去训练已交互；不采负样本，按分数降序、物品编号升序处理并列。'
              '仅有留出正样本的用户进入均值；无留出者仍列入人数审计。', '',
              '主 P@K=每用户命中/K 的宏平均，不足 K 的空位算未命中；'
              'P@返回数为每用户命中/实际返回数的宏平均。宏 R 为每用户召回率均值，微 R 为总命中/总正样本。'
              '无可评价用户时指标为 null，不记伪造的 0。', '',
              '零交互/少交互/温用户按训练不同物品数 0/1–2/至少3分组，互不重叠；'
              'cold 合并零交互与少交互，不能把少交互称为真正零历史。', '',
              '固定 Popularity、ItemKNN(topk=30)、MF/SocialMF(k=16,epochs=40,lr=0.01,lam=0.05,seed=42)，'
              'SocialMF alpha=0.6。所有算法只在相同场景训练矩阵拟合和评分，CSV 社交图固定，无参数搜索或合并重训。', '']
    def number(value):
        return 'null' if value is None else f'{value:.6f}'
    for scenario in a['scenarios']:
        lines += [f"## {scenario['name']}", '',
                  f"训练 {scenario['training_pairs']} 对、留出 {scenario['heldout_pairs']} 对、"
                  f"交集 {scenario['overlapping_pairs']} 对；模拟零历史选中 {len(scenario['selected_zero_history_users'])} 人。", '',
                  '| 算法 | 分层 | 全部/可评用户 | 命中/留出正样本 | P@10 | P@返回数 | 宏 R@10 | 微 R@10 |',
                  '|---|---|---|---|---|---|---|---|']
        for run in scenario['runs']:
            evaluation = run['evaluation']
            for cohort, summary in [('all', evaluation['overall']),
                                    *[(key, evaluation['cohorts'][key]) for key in ('zero','sparse','warm','cold')]]:
                lines.append(f"| {run['name']} | {cohort} | {summary['users']}/{summary['eligible_users']} | "
                             f"{summary['hits']}/{summary['heldout_positives']} | {number(summary['precision_at_k'])} | "
                             f"{number(summary['precision_available_macro'])} | {number(summary['recall_macro'])} | "
                             f"{number(summary['recall_micro'])} |")
        if scenario['selected_zero_history_users']:
            lines += ['', '固定选中用户：' + '、'.join(scenario['selected_zero_history_users']) + '。']
        lines += ['']
    lines += ['## 协议与限制', '',
              '原场景沿用 seed=42 每用户 20% 留出，度数<2全入训练，否则留出 max(1,floor(度数*0.2))。'
              '模拟场景用 seed=2026 从原训练度数>0的用户中固定抽取20人（不足则取全部），'
              '清空这些用户的训练行，并将其全部已观测物品作为留出；其他用户划分不变。'
              '抽样不读取留出标签，不按难易、成绩或社交度数挑人。', '',
              '模拟零历史仍保留已知用户及其 CSV 社交边，是有外部关系的传导设置，'
              '不是全新未知身份、无社交关系或时间外推实验。清空的交互也从热门度、相似度和其他模型训练中删除。'
              '两个场景的目标数及训练证据不同，不直接用跨场景分差判断算法改进。', '',
              '零历史 ItemKNN 的整行分数为0，结果仅由物品编号并列规则产生，不是个性化推荐；'
              'MF 零历史用户只有 L2 更新，其残留随机向量也没有兴趣证据。'
              'Popularity 提供全局热度，SocialMF 可用已知邻居信号，但此单次比较不能单独证明社交项的因果贡献。', '',
              'JSON 保存逐用户 Top-K 列索引、命中、度数、候选数、两份交互清单、图/数据/实现/环境指纹及未舍入汇总。'
              '位置索引从0开始，与顶层 users/items 对应；zero/sparse/warm 互斥，cold 是重叠汇总。', '',
              '这是固定配置、单次划分和单种子的诊断评价，不依据成绩选模型或参数，不声称显著性、因果社交增益或泛化优势。'
              '原留出已有历史使用，不是新的独立最终测试；模拟群体也来自同一合成数据。'
              '后续参数搜索只应使用训练/验证数据，并另设最终留出；时间泄漏、关系可靠性与真实用户效果未验证。', '',
              '原始六表、旧推荐成绩与 MF/SocialMF 训练诊断快照保留；新指标分母、并列规则和优化器不同，'
              '不能用新旧报告差值声称提升。', '']
    return '\n'.join(lines)
