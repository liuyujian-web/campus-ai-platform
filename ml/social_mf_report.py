"""Fixed training-only SocialMF diagnostic, without ranking evaluation."""
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from ml.data import build_matrix, load_all, social_edges
from ml.quality import check_data
from ml.recommend import MF, SocialMF, SOCIAL_MF_OPTIMIZER_VERSION, social_mf_loss_gradient
from ml.train import _leave_out


PROTOCOL = 'social_mf_training_optimizer_diagnostic_v1'
CONFIG = {'k': 16, 'epochs': 40, 'lr': .01, 'lam': .05, 'seed': 42}
ALPHA = .6


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def _final(R, W, model, alpha):
    total, reconstruction, penalty, social, dp, dq = social_mf_loss_gradient(
        R, model.P_, model.Q_, W, CONFIG['lam'], alpha)
    return {'objective': total, 'reconstruction': reconstruction, 'regularization': penalty,
            'social': social, 'user_gradient_l2': float(np.linalg.norm(dp)),
            'item_gradient_l2': float(np.linalg.norm(dq))}


def analyze_social_mf(data_dir='data'):
    quality = check_data(data_dir)
    report = {'schema_version': 1, 'protocol': PROTOCOL, 'ok': quality['ok'],
              'status': quality['status'], 'quality': quality, 'analysis': None}
    if not quality['ok']:
        return report
    try:
        data = load_all(data_dir)
        R = build_matrix(data['inter'], len(data['users']), len(data['items']))
        training, heldout = _leave_out(R, ratio=.2, seed=42)
        # Match the baseline's float32 undirected CSV graph, never infer from holdout.
        W = np.zeros((len(R), len(R)), dtype=np.float32)
        for i, j, weight in social_edges(data['social'], len(R)):
            W[i, j] = W[j, i] = weight
        np.fill_diagonal(W, 0.)
        baseline = MF(**CONFIG, record_history=True).fit(training)
        zero = SocialMF(**CONFIG, alpha=0., record_history=True).fit(training, W)
        same = np.array_equal(baseline.P_, zero.P_) and np.array_equal(baseline.Q_, zero.Q_)
        if not same:
            raise ValueError('alpha=0 failed exact MF factor reproduction.')
        social = SocialMF(**CONFIG, alpha=ALPHA, record_history=True).fit(training, W)
        runs = []
        for name, model, alpha in (('mf', baseline, 0.), ('social_alpha_zero', zero, 0.),
                                   ('social', social, ALPHA)):
            final = _final(training, W, model, alpha)
            for key, value in final.items():
                if model.history_[-1].get(key, 0.) != value:
                    raise ValueError('Final factors do not reproduce the last checkpoint.')
            runs.append({'name': name, 'alpha': alpha, 'optimizer': model.optimizer_version_,
                         'completed_epochs': model.n_iter_, 'history': model.history_, 'final': final})
        root = Path(__file__).resolve().parent
        analysis = {
            'scope': 'training-only formula diagnostic; no held-out predictions, ranking or cold-start metrics',
            'configuration': dict(CONFIG), 'alpha': ALPHA,
            'environment': {'python': platform.python_version(), 'numpy': np.__version__},
            'implementation_sha256': {name: hashlib.sha256(
                (root / name).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
                for name in ('recommend.py', 'data.py', 'train.py', 'social_mf_report.py')},
            'source_content_sha256': _fingerprint(data),
            'split': {'seed': 42, 'ratio': .2, 'shape': list(training.shape),
                      'policy': 'degree<2 all train; otherwise max(1,floor(degree*0.2)) holdout',
                      'training_pairs': int((training > 0).sum()),
                      'heldout_pairs': int((heldout > 0).sum()),
                      'overlapping_pairs': int(((training > 0) & (heldout > 0)).sum()),
                      'training_matrix_sha256': _fingerprint(training.tolist()),
                      'heldout_mask_sha256': _fingerprint((heldout > 0).tolist())},
            'graph': {'source': 'CSV weights, symmetrically assigned as float32; no inferred similarities',
                      'self_links': 'ignored (zero pairwise energy)',
                      'asymmetry_policy': 'A=(W+W.T)/2, no degree normalization',
                      'unordered_edges': int(np.count_nonzero(np.triu(W, 1))),
                      'isolated_users': int((W.sum(axis=1) == 0).sum()),
                      'matrix_sha256': _fingerprint(W.tolist())},
            'objective': 'MF observed sum/global L2 + alpha/4 * sum_ordered Wuv*||Pu-Pv||^2',
            'schedule': 'one row-major observed/global-L2 SGD epoch, then one synchronous social descent step',
            'alpha_zero_exact_mf_factors': bool(same), 'runs': runs,
            'zero_training_users': int(((training > 0).sum(axis=1) == 0).sum()),
        }
        report.update(status='warn', analysis=analysis)
    except (OSError, UnicodeError, KeyError, ValueError, FloatingPointError) as error:
        report.update(ok=False, status='fail', analysis=None,
                      error=f'Cannot complete SocialMF diagnostic ({type(error).__name__}).')
    return report


def social_mf_markdown(report):
    lines = ['# SocialMF 社交正则与训练集诊断', '']
    if not report['ok'] or report['analysis'] is None:
        return '\n'.join(lines + ['诊断未完整完成，不报告部分结果。', ''])
    a = report['analysis']
    lines += [f"协议：{report['protocol']}；优化器：{SOCIAL_MF_OPTIMIZER_VERSION}。", '',
              '## 目标与更新', '',
              '目标为 MF 正交互平方误差之和的一半＋全局 L2＋'
              'alpha/4 × 全部有序边 Wuv × 用户向量差的平方。对称 W 的每条无向边系数为 alpha/2，避免双计。', '',
              'A=(W+W.T)/2，自环贡献为零；不按度数归一化。社交梯度为 alpha*L(A)*P，'
              '其中 L=diag(A行和)-A；同时包含入边与出边。旧版加上差向量会推远用户，现在减去梯度。', '',
              '每轮先完成与 MF 一致的正交互/全局 L2 增量更新，再从同一份完整 P 计算全部社交梯度，'
              '统一写回 P；Q 不受社交项直接更新。这是分裂增量步骤，不是对总目标的一次全批梯度下降。', '',
              '手算两位用户 p=(0,2)、对称边权 1、alpha=0.5、lr=0.1、R 全零、lam=0：'
              '社交损失 1、梯度 (-1,1)，一步后 (0.1,1.9)，损失 0.81。'
              '若只给 W01=1，平均后边权为 0.5，两端梯度为 (-0.5,0.5)。', '',
              '## 固定训练过程', '',
              f"参数：{json.dumps(a['configuration'], sort_keys=True)}；社交项 alpha={a['alpha']}。",
              f"训练 {a['split']['training_pairs']} 对，留出 {a['split']['heldout_pairs']} 对，"
              f"交集 {a['split']['overlapping_pairs']} 对；留出仅核对划分，不生成预测或指标。",
              f"CSV 图含 {a['graph']['unordered_edges']} 条无向边、{a['graph']['isolated_users']} 位孤立用户；"
              '不从交互留出推导社交关系。', '',
              '| 运行 | 初始总目标 | 最终总目标 | 最终重建项 | 最终 L2 项 | 最终社交项 |',
              '|---|---|---|---|---|---|']
    for run in a['runs']:
        f = run['final']
        lines.append(f"| {run['name']} | {run['history'][0]['objective']:.6f} | {f['objective']:.6f} | "
                     f"{f['reconstruction']:.6f} | {f['regularization']:.6f} | {f['social']:.6f} |")
    lines += ['', 'alpha=0 与 MF 的最终两类因子逐元素完全相同；空图等价性另有独立回归验证。'
              '每次固定 40 轮，保留初始化与每轮末共 41 条状态，不早停、不选检查点。'
              '末条按最终因子重算损失及完整梯度复核。', '',
              '## 解释范围', '',
              '不同 alpha 对应不同目标，不能按上表总目标大小给算法排名。'
              '训练过程不保证任意学习率下目标单调下降、收敛或全局最优；高连接度会限制稳定步长。'
              '正交互重建不充分约束未观测候选排序，训练损失下降不证明推荐或冷启动改进。', '',
              '零交互但有社交邻居的用户可获得邻居信号；既无交互又无有效边者只有 L2，'
              '残留随机分量没有兴趣证据。未完成社交关系可靠性审查、排名指标修复、公平留出或冷启动评估。'
              '不把修正符号等同于“社交一定有效”。', '',
              '原始六表、MF 诊断快照及历史推荐报告保留。JSON 记录全部未舍入日志、环境和数据/实现/划分/图指纹；'
              '旧快照的实现指纹对应生成时的提交。', '']
    return '\n'.join(lines)
