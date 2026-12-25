/* Pure presentation of the existing evidence contract; no scoring or network calls. */
const RecommendationView=(()=>{
  const escape=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const finite=value=>typeof value==='number'&&Number.isFinite(value);
  const count=value=>Number.isSafeInteger(value)&&value>=0;
  const near=(a,b)=>finite(a)&&finite(b)&&Math.abs(a-b)<=Math.max(1e-7,5e-6*Math.max(Math.abs(a),Math.abs(b)));
  function number(value){
    if(!finite(value))return '未提供';
    const short=value===0?'0':String(Number(value.toPrecision(6)));
    return `<span class="evidence-number" title="接口原值：${escape(String(value))}">${escape(short)}</span>`;
  }
  // Display guard, not proof that the model or its inputs are correct.
  function usable(e,candidateId){
    if(!e||typeof e!=='object'||e.protocol!=='itemknn_retained_similarity_contributions_v1'
      ||e.ranking_policy!=='score_desc_new_posts_first_at_zero_existing_index_asc'
      ||!count(e.history_count)||!count(e.positive_contribution_count)
      ||e.positive_contribution_count>e.history_count||!Array.isArray(e.sources)||e.sources.length>3
      ||!finite(e.score_residual)
      ||['raw_score','reconstructed_score','displayed_contribution_sum','omitted_contribution_sum'].some(key=>!finite(e[key])||e[key]<0))return false;
    if(e.model==='new_content'){
      if(e.status!=='new_content'||e.model_topk!==null||e.positive_contribution_count!==0||e.raw_score!==0)return false;
    }else if(e.model==='itemknn'){
      const expected=e.positive_contribution_count?'supported':e.history_count===0?'no_history':'no_positive_contribution';
      if(e.status!==expected||!count(e.model_topk)||e.model_topk<1)return false;
    }else return false;
    if(e.sources.length!==Math.min(3,e.positive_contribution_count))return false;
    const ids=new Set();let sum=0,previous=Infinity;
    for(const source of e.sources){
      if(!source||typeof source.item_id!=='string'||!source.item_id||source.item_id===candidateId
        ||typeof source.title!=='string'||!source.title||ids.has(source.item_id)
        ||['interaction','similarity','contribution'].some(key=>!finite(source[key])||source[key]<=0)
        ||!near(source.interaction*source.similarity,source.contribution)||source.contribution>previous)return false;
      ids.add(source.item_id);sum+=source.contribution;previous=source.contribution;
    }
    if(!near(sum,e.displayed_contribution_sum)||!near(e.displayed_contribution_sum+e.omitted_contribution_sum,e.reconstructed_score)
      ||!near(e.raw_score,e.reconstructed_score)||!near(e.raw_score-e.reconstructed_score,e.score_residual))return false;
    const omitted=e.positive_contribution_count-e.sources.length;
    if((omitted===0&&e.omitted_contribution_sum!==0)||(omitted>0&&e.omitted_contribution_sum<=0)
      ||(e.positive_contribution_count===0&&(e.raw_score!==0||e.reconstructed_score!==0)))return false;
    return true;
  }
  const descriptions={
    supported:['协同评分有依据','下列来源是你的既有交互与保留相似度的评分分解，不是因果影响或喜好概率。'],
    no_history:['无历史 · 暂无个性化依据','此用户没有历史交互，协同得分为0；按同分规则返回，不推断兴趣。'],
    no_positive_contribution:['无正贡献 · 暂无个性化依据','有历史交互，但此候选没有保留的正相似度贡献；零分不代表不喜欢。'],
    new_content:['新内容 · 零分补位','此内容尚无模型交互特征，没有协同来源；同为零分时新内容优先，新内容按发布编号倒序。']
  };
  function evidence(e,itemId){
    if(!usable(e,itemId))return '<p class="evidence-status unavailable">解释明细不可用</p><p class="muted">解释缺失、协议未知或字段不一致；不补造来源，请刷新或检查服务。此处不代表没有历史。</p>';
    const [label,description]=descriptions[e.status];
    const heading=`<p class="evidence-status ${e.status}">${label}</p>`;
    const model=e.model==='itemknn'?`ItemKNN · topk=${e.model_topk}`:'新内容（尚未进入协同模型）';
    const sources=e.sources.length?`<ol class="evidence-sources">${e.sources.map(source=>`<li><div>${escape(source.title)} <span class="muted">（${escape(source.item_id)}）</span></div><div>历史交互值 ${number(source.interaction)} × 保留相似度 ${number(source.similarity)} = 贡献 ${number(source.contribution)}</div></li>`).join('')}</ol>`:'<p class="muted">没有可展示的正贡献来源，不生成替代来源。</p>';
    const omitted=e.positive_contribution_count-e.sources.length;
    const field=(title,value)=>`<dt>${title}</dt><dd>${value}</dd>`;
    const totals=field('已展示来源贡献合计',number(e.displayed_contribution_sum))
      +field(`未展示${omitted}项贡献合计`,number(e.omitted_contribution_sum))
      +field('完整贡献重建分数',number(e.reconstructed_score))
      +field('接口原始协同分数',number(e.raw_score))
      +field('重建残差（原始 − 重建）',number(e.score_residual));
    const rawTotals=[['已展示来源贡献合计','displayed_contribution_sum'],['未展示来源贡献合计','omitted_contribution_sum'],
      ['完整贡献重建分数','reconstructed_score'],['接口原始协同分数','raw_score'],['重建残差','score_residual']]
      .map(([label,key])=>field(label,escape(String(e[key])))).join('');
    const rawSources=e.sources.map(source=>field(`来源 ${escape(source.item_id)}：交互值 / 相似度 / 贡献`,
      [source.interaction,source.similarity,source.contribution].map(value=>escape(String(value))).join(' / '))).join('');
    const raw=`<details class="evidence-raw"><summary>查看接口原始数值（${escape(itemId||'未提供编号')}）</summary><p class="muted">下列为接口数值转成文本后的原值，不额外舍入；不是原始JSON字节。</p><dl class="evidence-totals">${rawTotals}${rawSources}</dl></details>`;
    return `${heading}<details class="recommendation-evidence"><summary>查看评分依据（${escape(itemId||'未提供编号')}）</summary><p>${description}</p><dl class="evidence-totals">${field('模型',model)}${field('历史交互条目数',String(e.history_count))}${field('全部正贡献来源数',String(e.positive_contribution_count))}</dl><p>展示${e.sources.length}项来源（最多3项，按贡献降序），不是全部历史：</p>${sources}<dl class="evidence-totals">${totals}</dl><p class="muted">卡片显示分数由接口按4位小数舍入，不是喜好概率。已展示贡献 + 未展示贡献 = 完整重建分数；残差保留正负号，不是误差率。明细数值为6位有效数字，可展开下方接口原始数值；舍入后视觉合计可能略有差异。</p>${raw}<p class="muted">同分规则：同为零分时新内容优先；新内容按发布编号倒序，基础内容按原始物品索引升序。排序与来源均来自接口，不由页面重新计算。</p></details>`;
  }
  function card(item){
    const row=item&&typeof item==='object'?item:{};
    return `<article class="card"><h3 class="t">${escape(row.title)}</h3><div class="m">${escape(row.item_id||'未提供编号')} · ${escape(row.category)} · 显示分数 ${number(row.score)}</div><div class="r">${escape(row.reason)}</div>${evidence(row.evidence,row.item_id)}</article>`;
  }
  function render(list){return list.map(card).join('');}
  return Object.freeze({render,card,evidence,number});
})();
if(typeof module!=='undefined'&&module.exports)module.exports=RecommendationView;
