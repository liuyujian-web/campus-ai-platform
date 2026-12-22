"""Training-only MF optimizer diagnostic; never evaluate held-out scores."""
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from ml.data import build_matrix, load_all
from ml.quality import check_data
from ml.recommend import MF, MF_OPTIMIZER_VERSION, mf_loss_gradient
from ml.train import _leave_out


PROTOCOL = 'mf_training_optimizer_diagnostic_v1'
CONFIG = {'k': 16, 'epochs': 40, 'lr': .01, 'lam': .05, 'seed': 42}


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def analyze_mf_optimizer(data_dir='data'):
    quality = check_data(data_dir)
    report = {'schema_version': 1, 'protocol': PROTOCOL, 'ok': quality['ok'],
              'status': quality['status'], 'quality': quality, 'analysis': None}
    if not quality['ok']:
        return report
    try:
        data = load_all(data_dir)
        R = build_matrix(data['inter'], len(data['users']), len(data['items']))
        training, heldout = _leave_out(R, ratio=.2, seed=42)
        model = MF(**CONFIG, record_history=True).fit(training)
        objective, reconstruction, penalty, dP, dQ = mf_loss_gradient(training, model.P_, model.Q_, CONFIG['lam'])
        root = Path(__file__).resolve().parent
        report['analysis'] = {
            'scope': 'training matrix only; no held-out transform, scores, ranking or metrics',
            'optimizer': MF_OPTIMIZER_VERSION, 'configuration': dict(CONFIG),
            'environment': {'python': platform.python_version(), 'numpy': np.__version__},
            'implementation_sha256': {name: hashlib.sha256(
                (root / name).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
                for name in ('recommend.py', 'data.py', 'train.py', 'mf_report.py')},
            'source_content_sha256': _fingerprint(data),
            'split': {'kind': 'per-user observed item holdout', 'seed': 42, 'ratio': .2,
                      'policy': 'fewer than two items: all train; otherwise max(1, floor(degree*0.2)) held out',
                      'shape': list(training.shape), 'training_pairs': int((training > 0).sum()),
                      'heldout_pairs': int((heldout > 0).sum()),
                      'overlapping_pairs': int(((training > 0) & (heldout > 0)).sum()),
                      'training_matrix_sha256': _fingerprint(training.tolist()),
                      'heldout_mask_sha256': _fingerprint((heldout > 0).tolist())},
            'objective': {'definition': '0.5*sum_(Rij>0)(Pi dot Qj - Rij)^2 + 0.5*lam*(sum(P^2)+sum(Q^2))',
                          'reduction': 'sum, not mean', 'unobserved_reconstruction': False,
                          'regularization': 'global L2 split over observed user/item degrees',
                          'order': 'row-major positive pairs; both gradients at old pair factors',
                          'zero_degree': 'one L2-only step per epoch; no learned preference evidence'},
            'completed_epochs': model.n_iter_, 'history': model.history_,
            'final': {'objective': objective, 'reconstruction': reconstruction, 'regularization': penalty,
                      'user_gradient_l2': float(np.linalg.norm(dP)), 'item_gradient_l2': float(np.linalg.norm(dQ))},
            'zero_training_users': int(((training > 0).sum(axis=1) == 0).sum()),
            'zero_training_items': int(((training > 0).sum(axis=0) == 0).sum()),
        }
        report['status'] = 'warn'  # training objective is not a ranking evaluation
    except (OSError, UnicodeError, KeyError, ValueError, FloatingPointError) as error:
        report.update(ok=False, status='fail',
                      error=f'Cannot complete MF training diagnostic ({type(error).__name__}).')
    return report


def mf_optimizer_markdown(report):
    lines = ['# MF 更新公式与训练集诊断', '']
    if not report['ok'] or report['analysis'] is None:
        return '\n'.join(lines + ['诊断未完整完成，不报告部分训练结果。', ''])
    analysis = report['analysis']
    history = analysis['history']
    lines += [f"协议：{report['protocol']}；优化器：{analysis['optimizer']}。", '',
              f"固定参数：{json.dumps(analysis['configuration'], ensure_ascii=False, sort_keys=True)}。",
              f"训练 {analysis['split']['training_pairs']} 对；留出 {analysis['split']['heldout_pairs']} 对，"
              f"交集 {analysis['split']['overlapping_pairs']} 对。留出仅核对划分，不生成预测或指标。", '',
              '## 目标和修正', '',
              '目标为正交互上平方误差之和的一半，加全体用户/物品因子 L2 范数平方和乘 lam/2。'
              'R=0 表示未观测，不作为负样本重建；正值是目标而非置信权重。', '',
              '旧代码先改 P 再用新的 P 更新 Q，两个梯度不在同一状态；现在每对更新前复制旧 P/Q，'
              '按同一旧误差同时计算梯度。旧每对 lam 正则会随交互度重复计权；'
              '现在每对分别使用 lam/用户度数、lam/物品度数，使分量目标之和对应全局 L2。', '',
              '度数为零的因子每轮执行一次纯 L2 步骤；它们没有重建梯度，保留的随机分量不是兴趣证据。'
              '所有正交互按固定用户/物品行序遍历，不打乱、不采负样本、不合并验证或留出重训。', '',
              '## 固定训练过程', '',
              '| 状态 | 训练目标 | 重建项 | L2 项 | 用户梯度范数 | 物品梯度范数 |',
              '|---|---|---|---|---|---|']
    for name, row in (('初始化', history[0]), ('最终', history[-1])):
        lines.append(f"| {name} | {row['objective']:.6f} | {row['reconstruction']:.6f} | "
                     f"{row['regularization']:.6f} | {row['user_gradient_l2']:.6f} | {row['item_gradient_l2']:.6f} |")
    lines += ['', f"完成 {analysis['completed_epochs']} 轮，记录初始化及每轮末共 {len(history)} 条状态；"
              f"有 {analysis['zero_training_users']} 位零交互训练用户、{analysis['zero_training_items']} 个零交互物品。", '',
              'JSON 保留全部未舍入日志、划分与实现指纹和环境。末条损失/梯度用最终因子重新计算核对；'
              '开启记录不改变更新，不按曲线早停或挑选检查点。', '',
              '## 解释范围', '',
              '这是对明确定义目标的确定性增量梯度优化，不是每轮一次全批梯度下降；'
              '正则分量的梯度之和在同一状态对应全局梯度，但沿不同更新状态逐步执行不等价于一次全局更新。'
              '任意学习率下不保证每轮损失下降、收敛或找到全局最优。', '',
              '仅正交互重建不能充分约束未观测候选的排序；训练目标下降不等于推荐 P@K、冷启动或泛化提升。'
              'SocialMF 更新/社交项及公平留出评价尚未在本项修复。'
              '不覆盖原始六表、教师参考或旧 recommend 报告，不用新旧训练目标或历史排名分数差声称效果改进。', '']
    return '\n'.join(lines)
