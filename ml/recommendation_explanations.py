"""Additive evidence for the live nonnegative ItemKNN scorer; no LLM claims."""
import math

import numpy as np


PROTOCOL = 'itemknn_retained_similarity_contributions_v1'
RANKING_POLICY = 'score_desc_new_posts_first_at_zero_existing_index_asc'
RTOL, ATOL = 5e-6, 1e-7


class ItemKNNEvidence:
    """Explain R[u,h] * effective_S[h,j], including the omitted contribution.

    The caller obtains effective_S from ItemKNN.score(identity), using its real
    row pruning and tie behavior. This class does not approximate top-k pruning
    or infer preferences from categories, social neighbors or heldout labels.
    """

    def __init__(self, history, effective_similarity, scores, items, *, topk):
        R, S, scores = map(np.asarray, (history,effective_similarity,scores))
        if (R.ndim!=2 or min(R.shape)==0 or S.shape!=(R.shape[1],R.shape[1])
                or scores.shape!=R.shape or any(a.dtype.kind not in 'fiu' or
                    not np.isfinite(a).all() or (a<0).any() for a in (R,S,scores))):
            raise ValueError('Expected aligned finite nonnegative ItemKNN inputs.')
        if np.any(np.diag(S)) or not np.allclose(R @ S,scores,rtol=RTOL,atol=ATOL):
            raise ValueError('ItemKNN evidence does not reproduce the supplied scores.')
        for name,value in (('topk',topk),):
            if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<1:
                raise ValueError(f'{name} must be a positive integer.')
        if (len(items)!=R.shape[1] or any(not isinstance(row,dict) or not isinstance(row.get(key),str) or not row[key]
                for row in items for key in ('item_id','title'))
                or len({row['item_id'] for row in items})!=len(items)):
            raise ValueError('Unique ordered item IDs/titles must align with the scorer.')
        # Own the audited snapshot; caller changes cannot detach its evidence.
        self.R, self.S, self.scores = R.copy(),S.copy(),scores.copy()
        self.items = [dict(row) for row in items]
        self.topk, self.max_sources = int(topk),3

    def explain(self, user_index, item_index):
        for index,size in ((user_index,len(self.R)),(item_index,self.R.shape[1])):
            if isinstance(index,(bool,np.bool_)) or not isinstance(index,(int,np.integer)) or not 0<=index<size:
                raise ValueError('Index outside the audited snapshot.')
        if self.R[user_index,item_index]>0:
            raise ValueError('Only unobserved candidates can be explained as recommendations.')
        row = self.R[user_index].astype(float)
        contributions = row * self.S[:,item_index].astype(float)
        indices = sorted(np.flatnonzero(contributions>0).tolist(),key=lambda h:(-contributions[h],h))
        shown,omitted = indices[:self.max_sources],indices[self.max_sources:]
        total = math.fsum(float(contributions[h]) for h in indices)
        raw = float(self.scores[user_index,item_index])
        if not math.isclose(total,raw,rel_tol=RTOL,abs_tol=ATOL):
            raise ValueError('Contribution sum differs from the actual score.')
        history_count = int(np.count_nonzero(row))
        status = 'supported' if indices else 'no_history' if history_count==0 else 'no_positive_contribution'
        sources = [{'item_id':self.items[h]['item_id'],'title':self.items[h]['title'],
                    'interaction':float(row[h]),'similarity':float(self.S[h,item_index]),
                    'contribution':float(contributions[h])} for h in shown]
        evidence = {'protocol':PROTOCOL,'model':'itemknn','status':status,'model_topk':self.topk,
                    'ranking_policy':RANKING_POLICY,'raw_score':raw,'reconstructed_score':total,
                    'score_residual':raw-total,'history_count':history_count,
                    'positive_contribution_count':len(indices),'sources':sources,
                    'displayed_contribution_sum':math.fsum(float(contributions[h]) for h in shown),
                    'omitted_contribution_sum':math.fsum(float(contributions[h]) for h in omitted)}
        if status=='supported':
            details = '；'.join(f"《{s['title'][:40]}》（{s['item_id']}）贡献{s['contribution']:.6g}"
                               for s in sources)
            reason = f'依据你的既有交互：{details}。'
            if omitted:
                reason += f"另有{len(omitted)}项贡献合计{evidence['omitted_contribution_sum']:.6g}。"
            reason += f'协同得分合计{raw:.6g}，不是喜好概率。'
        elif status=='no_history':
            reason = '暂无你的历史交互，协同得分为0；按同分规则返回，暂无个性化依据。'
        else:
            reason = '你的历史与该内容没有保留的正相似度贡献，协同得分为0；按同分规则返回，暂无个性化依据。'
        return {'reason':reason,'evidence':evidence}


def new_content_explanation(history_count):
    if type(history_count) is not int or history_count<0:
        raise ValueError('History count must be a nonnegative integer.')
    return {'reason':'社群新发布内容，尚无模型交互特征，作为零分新内容补位；同为零分时新内容优先，新内容之间按发布编号倒序。暂无个性化依据。',
            'evidence':{'protocol':PROTOCOL,'model':'new_content','status':'new_content','model_topk':None,
                        'ranking_policy':RANKING_POLICY,'raw_score':0.,'reconstructed_score':0.,'score_residual':0.,
                        'history_count':history_count,'positive_contribution_count':0,'sources':[],
                        'displayed_contribution_sum':0.,'omitted_contribution_sum':0.}}
