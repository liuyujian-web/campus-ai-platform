"""Read-only audit of the online ItemKNN configuration on the base CSV catalog."""
from collections import Counter
import hashlib
from pathlib import Path
import platform

import numpy as np

from ml.data import build_matrix, load_all
from ml.quality import check_data
from ml.recommend import ItemKNN
from ml.recommendation_grid import _fingerprint
from ml.recommendation_explanations import ItemKNNEvidence, PROTOCOL


def analyze_recommendation_explanations(data_dir='data'):
    quality = check_data(data_dir)
    report = {'schema_version':1,'protocol':PROTOCOL,'ok':quality['ok'],
              'status':quality['status'],'quality':quality,'analysis':None}
    if not quality['ok']:
        return report
    try:
        data = load_all(data_dir)
        for table,prefix,key in (('items','i','item_id'),('users','u','user_id')):
            if [row[key] for row in data[table]]!=[f'{prefix}{i+1:04d}' for i in range(len(data[table]))]:
                raise ValueError('CSV row IDs must align with canonical matrix indices.')
        R = build_matrix(data['inter'],len(data['users']),len(data['items']))
        model = ItemKNN(topk=30).fit(R)
        scores = model.score(R)
        kernel = model.score(np.eye(R.shape[1],dtype=R.dtype))
        basis = ItemKNNEvidence(R,kernel,scores,data['items'],topk=model.topk)
        users = []
        for i,user in enumerate(data['users']):
            candidates = [j for j in np.argsort(-scores[i],kind='stable') if R[i,j]==0][:10]
            recommendations = [{'item_id':data['items'][j]['item_id'],'score':round(float(scores[i,j]),4),
                                **basis.explain(i,int(j))} for j in candidates]
            users.append({'user_id':user['user_id'],'recommendations':recommendations})
        rows = [row for user in users for row in user['recommendations']]
        root = Path(__file__).resolve().parent
        report.update(status='warn',analysis={
            'scope':'online ItemKNN topk=30; full base CSV history; no online database or holdout evaluation',
            'model_topk':30,'requested_k':10,'users':users,
            'summary':{'recommendations':len(rows),'users_without_candidates':sum(not u['recommendations'] for u in users),
                       'status_counts':dict(sorted(Counter(r['evidence']['status'] for r in rows).items())),
                       'max_abs_score_residual':max((abs(r['evidence']['score_residual']) for r in rows),default=0.)},
            'environment':{'python':platform.python_version(),'numpy':np.__version__},
            'source_content_sha256':_fingerprint(data),'score_sha256':_fingerprint(scores.tolist()),
            'effective_similarity_sha256':_fingerprint(kernel.tolist()),
            'implementation_sha256':{name:hashlib.sha256((root/name).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
                                     for name in ('recommendation_explanations.py','recommendation_explanation_report.py',
                                                  'recommend.py','data.py')},
            'limitations':['No semantic preference, causal influence or probability is inferred from contributions.',
                           'This online baseline is not the frozen grid winner topk=60; no model reselection.',
                           'Base CSV only; new online posts are covered by integration tests, not read from a user database.',
                           'No holdout labels, recommendation accuracy or new final evaluation in this audit.'],
        })
    except (OSError,UnicodeError,KeyError,TypeError,ValueError,FloatingPointError) as error:
        report.update(ok=False,status='fail',analysis=None,
                      error=f'Cannot complete recommendation explanation audit ({type(error).__name__}).')
    return report


def recommendation_explanations_markdown(report):
    lines = ['# 线上 ItemKNN 推荐解释复核','']
    if not report['ok'] or report['analysis'] is None:
        return '\n'.join(lines+['解释复核未完整完成，不报告部分结果。',''])
    a = report['analysis']
    s = a['summary']
    lines += [f"协议：{report['protocol']}。线上配置ItemKNN topk=30，原始CSV全量交互拟合，每用户最多10条未读推荐。",'',
              '使用真实score(identity)取得裁剪后的相似度矩阵，沿用评分器的逐行裁剪及并列行为；'
              '每项贡献为历史交互值乘保留相似度，核对全部贡献合计与未舍入评分。'
              '最多列3项贡献，并记录其余贡献合计与浮点残差，不把前三项冒充全部来源。','',
              f"共{s['recommendations']}条，{s['users_without_candidates']}名用户无未读候选；状态统计："
              f"{s['status_counts']}。最大绝对评分重建残差：{s['max_abs_score_residual']:.9g}。",'',
              '## 固定样例（按用户编号取前3名有推荐者，每人首条）','',
              '| 用户 | 物品 | 状态 | 未舍入评分 | 显示贡献合计 | 其余贡献 |',
              '|---|---|---|---|---|---|']
    examples = [u for u in a['users'] if u['recommendations']][:3]
    for user in examples:
        row = user['recommendations'][0]
        e = row['evidence']
        lines.append(f"| {user['user_id']} | {row['item_id']} | {e['status']} | {e['raw_score']:.9g} | "
                     f"{e['displayed_contribution_sum']:.9g} | {e['omitted_contribution_sum']:.9g} |")
    lines += ['', 'JSON保留全部用户推荐、历史物品编号/标题、交互值、保留相似度、逐项贡献、未显示贡献和未舍入评分。'
              '零历史或无正贡献者明确标为暂无个性化依据；新发布内容尚无模型特征，仅按零分补位，'
              '线上同分时新内容优先，发布编号倒序；新内容的真实持久化/缓存流程由接口测试覆盖。','',
              '本报告不读取在线数据库；解释只涉及用户本人的历史，不据类别编造兴趣，也不使用社交关系或大模型生成事实。'
              '贡献是线性评分的算术分解，不是喜好概率、语义因果或社交影响证明。','',
              '这是当前线上topk=30配置的解释审计，未将其替换成冻结网格选定的topk=60。'
              '不读取留出标签算成绩、不重新选参、不声称推荐效果提升或新的最终评估；六表、冻结实验及旧报告保留。','']
    return '\n'.join(lines)
