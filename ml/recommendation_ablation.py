"""One-factor controls for the frozen selected SocialMF; validation only."""
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from ml import recommendation_grid as G
from ml.data import load_all
from ml.quality import check_data
from ml.ranking import evaluate_ranking
from ml.recommend import MF, SocialMF
from ml.recommendation_snapshot import _same, validate_recommendation_snapshot


PROTOCOL = 'frozen_social_mf_one_factor_validation_ablation_v1'
FROZEN_INPUT = Path(__file__).resolve().parents[1]/'reports/recommendation_grid.json'
PERMUTATION_SEED = 2028


def ablation_variants(params, W):
    """All controls declared before scoring, retaining seed/epochs/base settings."""
    permutation = np.random.default_rng(PERMUTATION_SEED).permutation(len(W))
    variants = [
        ('full', dict(params), W.copy(), '冻结配置与原始加权图'),
        ('no_social', {**params, 'alpha': 0.}, W.copy(), '仅将 alpha 设为0'),
        ('empty_graph', dict(params), np.zeros_like(W), '仅清空图的边'),
        ('unit_weights', dict(params), (W>0).astype(W.dtype), '仅将正边权置为1'),
        ('permuted_users', dict(params), W[np.ix_(permutation,permutation)].copy(),
         '仅固定置换图的用户映射，全局拓扑和权重保留'),
        ('no_l2', {**params, 'lam': 0.}, W.copy(), '仅将全局 L2 系数 lam 设为0'),
    ]
    return variants, permutation.tolist()


def paired_differences(base, variant):
    """Variant minus full, on identical users/targets. Descriptive, no p-values."""
    _same([base['protocol'],base['k'],base['cold_threshold']],
          [variant['protocol'],variant['k'],variant['cold_threshold']])
    if len(base['users'])!=len(variant['users']):
        raise ValueError('Paired users must align.')
    rows=[]
    for left,right in zip(base['users'],variant['users']):
        keys=('user_index','training_interactions','heldout_positives','candidate_count','eligible')
        _same([left[k] for k in keys],[right[k] for k in keys])
        for row in (left,right):
            if (type(row['hits']) is not int or not 0<=row['hits']<=min(base['k'],row['heldout_positives'],row['candidate_count'])
                    or row['eligible'] is not (row['heldout_positives']>0)):
                raise ValueError('Invalid paired hit counts or eligibility.')
        rows.append({key:left[key] for key in keys} | {
            'full_hits':left['hits'],'variant_hits':right['hits'],'delta_hits':right['hits']-left['hits']})
    def summarize(members):
        eligible=[r for r in members if r['eligible']]
        n=len(eligible)
        delta=sum(r['delta_hits'] for r in eligible)
        positives=sum(r['heldout_positives'] for r in eligible)
        return {'users':len(members),'eligible_users':n,
                'higher_hits_users':sum(r['delta_hits']>0 for r in eligible),
                'equal_hits_users':sum(r['delta_hits']==0 for r in eligible),
                'lower_hits_users':sum(r['delta_hits']<0 for r in eligible),
                'net_hits':delta,'delta_precision_at_k':delta/(n*base['k']) if n else None,
                'delta_recall_macro':sum(r['delta_hits']/r['heldout_positives'] for r in eligible)/n if n else None,
                'delta_recall_micro':delta/positives if positives else None}
    threshold=base['cold_threshold']
    return {'direction':'variant minus full', 'overall':summarize(rows),
            'cohorts':{'zero':summarize([r for r in rows if r['training_interactions']==0]),
                       'sparse':summarize([r for r in rows if 0<r['training_interactions']<threshold]),
                       'warm':summarize([r for r in rows if r['training_interactions']>=threshold]),
                       'cold':summarize([r for r in rows if r['training_interactions']<threshold])},
            'users':rows}


def _frozen_validation(scores, evaluation):
    return {'score_sha256':G._fingerprint(scores.tolist()),
            'validation':{'overall':evaluation['overall'],'cohorts':evaluation['cohorts'],
                          'user_hits':[r['hits'] for r in evaluation['users']],
                          'top_indices_sha256':G._fingerprint([r['top_indices'] for r in evaluation['users']])}}


def _reproduce(row, scores, evaluation):
    _same(_frozen_validation(scores,evaluation),{key:row[key] for key in ('score_sha256','validation')})


class AblationFailure(ValueError):
    def __init__(self,run_id):
        self.run_id=run_id
        super().__init__(f'Ablation {run_id} failed; no partial results.')


def evaluate_ablation(training, validation, W, anchor, matched_mf):
    """No historical-label argument, no parameter search, no reselection/refit."""
    core={key:value for key,value in anchor['params'].items() if key!='alpha'}
    _same(core,matched_mf['params'])
    if anchor['model']!='socialmf' or matched_mf['model']!='mf':
        raise ValueError('Expected frozen SocialMF and matched-core MF.')
    # Reproduce the matched MF first; full SocialMF must also reproduce before controls.
    mf=MF(**core).fit(training)
    mf_scores=mf.score(training)
    mf_evaluation=evaluate_ranking(training,validation,mf_scores,G.K,cold_threshold=G.COLD_THRESHOLD)
    _reproduce(matched_mf,mf_scores,mf_evaluation)
    variants,permutation=ablation_variants(anchor['params'],W)
    runs=[]
    for run_id,params,graph,change in variants:
        try:
            model=SocialMF(**params).fit(training,graph)
            scores=model.score(training)
            evaluation=evaluate_ranking(training,validation,scores,G.K,cold_threshold=G.COLD_THRESHOLD)
            if run_id=='full':
                _reproduce(anchor,scores,evaluation)
            if run_id in ('no_social','empty_graph'):
                if not np.array_equal(model.P_,mf.P_) or not np.array_equal(model.Q_,mf.Q_):
                    raise ValueError('Disabled social control does not reproduce matched MF factors.')
            runs.append({'run_id':run_id,'change':change,'params':params,'optimizer':model.optimizer_version_,
                         'graph':{'matrix_sha256':G._fingerprint(graph.tolist()),
                                  'unordered_edges':int(np.count_nonzero(np.triu(graph,1))),
                                  'total_unordered_weight':float(np.triu(graph.astype(float),1).sum())},
                         'score_sha256':G._fingerprint(scores.tolist()),
                         'factors_sha256':G._fingerprint([model.P_.tolist(),model.Q_.tolist()]),
                         'evaluation':evaluation})
        except (ValueError,FloatingPointError) as error:
            raise AblationFailure(run_id) from error
    return {'runs':runs,
            'matched_mf_audit':{'candidate_id':matched_mf['candidate_id'],'params':core,
                                'score_sha256':G._fingerprint(mf_scores.tolist()),
                                'factors_sha256':G._fingerprint([mf.P_.tolist(),mf.Q_.tolist()]),
                                'no_social_and_empty_graph_exact_mf_factors':True},
            'graph_permutation':{'seed':PERMUTATION_SEED,'mapping_new_user_to_original_graph_user':permutation},
            'paired_differences':[{'run_id':run['run_id'],**paired_differences(runs[0]['evaluation'],run['evaluation'])}
                                  for run in runs[1:]]}


def analyze_recommendation_ablation(data_dir='data',*,frozen_path=FROZEN_INPUT):
    quality=check_data(data_dir)
    report={'schema_version':1,'protocol':PROTOCOL,'ok':quality['ok'],'status':quality['status'],
            'quality':quality,'analysis':None}
    if not quality['ok']:
        return report
    try:
        frozen=json.loads(Path(frozen_path).read_text(encoding='utf-8'))
        data=load_all(data_dir)
        a,tr,va,historical,W=validate_recommendation_snapshot(frozen,data)
        anchor=next(r for r in a['results'] if r['candidate_id']==a['selection']['selected_by_model']['socialmf'])
        core={k:v for k,v in anchor['params'].items() if k!='alpha'}
        matched=next(r for r in a['results'] if r['model']=='mf' and r['params']==core)
        result=evaluate_ablation(tr,va,W,anchor,matched)
        root=Path(__file__).resolve().parent
        report.update(status='warn',analysis={
            **result,'frozen_grid_sha256':G._fingerprint(frozen),'source_content_sha256':G._fingerprint(data),
            'environment':{'python':platform.python_version(),'numpy':np.__version__},
            'implementation_sha256':{name:hashlib.sha256((root/name).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
                                     for name in ('recommendation_snapshot.py','recommendation_ablation.py')},
            'frozen_implementation_sha256':a['implementation_sha256'],
            'users':a['users'],'items':a['items'],'split':a['split'],
            'frozen_selection':a['selection'],
            'anchor':{key:anchor[key] for key in ('candidate_id','model','params')},
            'scope':'descriptive ablation on reused selection validation; historical holdout not evaluated',
            'protocol_rules':{'parameter_search':False,'reselection':False,'train_validation_refit':False,
                              'historical_holdout_evaluated':False,'new_final_evaluation':False,
                              'ranking_protocol':a['ranking_protocol'],'k':G.K,'cold_threshold':G.COLD_THRESHOLD,
                              'context_features':'not connected to these recommenders; no context ablation claimed'},
        })
    except (OSError,UnicodeError,KeyError,TypeError,IndexError,StopIteration,ValueError,FloatingPointError) as error:
        report.update(ok=False,status='fail',analysis=None,
                      error=f'Cannot complete recommendation ablation ({type(error).__name__}).')
        if isinstance(error,AblationFailure):
            report['failed_run_id']=error.run_id
    return report


def recommendation_ablation_markdown(report):
    lines=['# 冻结 SocialMF 配置的单因素消融','']
    if not report['ok'] or report['analysis'] is None:
        return '\n'.join(lines+['消融未完整完成，不报告部分结果。',''])
    a=report['analysis']
    parts=a['split']['partitions']
    lines += [f"协议：{report['protocol']}。固定上一轮SocialMF选定项 {a['anchor']['candidate_id']}："
              f"{json.dumps(a['anchor']['params'],ensure_ascii=False,sort_keys=True)}。",'',
              f"训练{parts['train']['pairs']}对、验证{parts['validation']['pairs']}对、历史留出"
              f"{parts['historical_holdout']['pairs']}对。只使用训练历史拟合和评分，验证标签计算指标；"
              '不按历史留出标签计算成绩。全目录候选及并列规则沿用冻结网格。','',
              '先复核冻结36项清单、逐用户命中汇总、选择规则、数据/代码/环境/图/划分指纹，'
              '再重现匹配MF及完整SocialMF的评分、Top-K指纹和全部验证指标，未重跑参数网格。'
              '指纹与内部核对不证明快照来源真实性；冻结输入应是已审阅的版本控制文件。','',
              f"消融锚点来自SocialMF族内选定项，不是整体选定项 {a['frozen_selection']['selected_candidate_id']}。"
              f"匹配MF为 {a['matched_mf_audit']['candidate_id']}；独立拟合该MF和六个SocialMF运行，共7次拟合。",'',
              '## 固定运行','',
              '| 运行 | 唯一改动 | 验证命中 | P@10 | 宏R@10 | 微R@10 |',
              '|---|---|---|---|---|---|']
    for run in a['runs']:
        m=run['evaluation']['overall']
        lines.append(f"| {run['run_id']} | {run['change']} | {m['hits']} | {m['precision_at_k']:.6f} | "
                     f"{m['recall_macro']:.6f} | {m['recall_micro']:.6f} |")
    lines += ['', '六项均固定同一划分、初始化种子、维数、步长和轮数；每次只改变声明因素。'
              'no_social置alpha=0；empty_graph只清空边；unit_weights保留拓扑并将正边权设为1；'
              f"permuted_users用seed={PERMUTATION_SEED}固定置换图的用户映射，保留全局拓扑及权重；"
              'no_l2只置lam=0。不根据结果追加种子、挑图或重新选最优。','',
              'no_social与empty_graph的两类因子均与匹配MF逐元素完全一致。'
              '单位边权会改变总社交强度，不能单独归因为边权排序；用户置换是单次负对照，'
              '不保持每个具体用户的度数，不是置换检验或显著性结论。','',
              '## 配对差异（对照减完整模型）','',
              '| 对照 | 可评用户 | 命中增加/相同/减少人数 | 净命中变化 | ΔP@10 | Δ宏R@10 |',
              '|---|---|---|---|---|---|']
    for pair in a['paired_differences']:
        s=pair['overall']
        lines.append(f"| {pair['run_id']} | {s['eligible_users']} | {s['higher_hits_users']}/"
                     f"{s['equal_hits_users']}/{s['lower_hits_users']} | {s['net_hits']:+d} | "
                     f"{s['delta_precision_at_k']:+.6f} | {s['delta_recall_macro']:+.6f} |")
    lines += ['', '差值方向为对照减完整模型，正值表示该对照本次分数更高；保留全部结果，不按消融重新排名或改参数。'
              'JSON含逐用户Top-K、命中差，以及zero/sparse/warm/cold的配对分母和差值；无可评组记null。','',
              '## 解释范围','',
              '情境特征尚未接入这些推荐算法，因此没有“去掉情境”的已实现对照。'
              '本项只评估实际使用的社交项、图、边权和L2；关闭L2不代表关闭社交正则。','',
              '这是选参后在同一验证集上的描述性消融，存在选择偏差；单划分、单初始化和单个固定置换，'
              '不能据分差声称泛化提升、因果社交贡献、统计显著性或真实冷启动效果。'
              '原历史留出已有使用，仍需独立新数据做最终评价；不合并训练/验证重训、不评估历史留出。','',
              '六张原始CSV、冻结推荐网格和全部旧报告保留。JSON记录完整运行、配对结果、固定置换映射及实现/来源指纹。','']
    return '\n'.join(lines)
