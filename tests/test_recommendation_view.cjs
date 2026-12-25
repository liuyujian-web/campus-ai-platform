// Pure HTML renderer checks, plus optional actual API JSON received on stdin.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const view=require('../app/static/recommendation_view.js');
const protocol='itemknn_retained_similarity_contributions_v1';
const ranking='score_desc_new_posts_first_at_zero_existing_index_asc';
const source=(id,value)=>({item_id:id,title:`历史${id}`,interaction:1,similarity:value,contribution:value});
function evidence(status='supported'){
  const supported=status==='supported';
  return {protocol,ranking_policy:ranking,model:status==='new_content'?'new_content':'itemknn',status,
    model_topk:status==='new_content'?null:30,history_count:status==='no_history'?0:5,
    positive_contribution_count:supported?4:0,sources:supported?[source('i0001',.3),source('i0002',.2),source('i0003',.1)]:[],
    raw_score:supported?.65:0,reconstructed_score:supported?.65:0,score_residual:0,
    displayed_contribution_sum:supported?.6:0,omitted_contribution_sum:supported?.05:0};
}
const row=e=>({item_id:'i0060',title:'推荐资料',category:'课程资料',score:e.raw_score,reason:'来自接口的理由',evidence:e});
const tests=[];const test=(name,call)=>tests.push([name,call]);
test('supported evidence shows real product, all counts, totals and caveats',()=>{
  const e=evidence();e.sources[0].interaction=2;e.sources[0].similarity=.15;
  const html=view.card(row(e));
  for(const text of ['协同评分有依据','ItemKNN · topk=30','历史交互条目数','全部正贡献来源数',
    '展示3项来源','未展示1项贡献合计','0.05','完整贡献重建分数','0.65','重建残差','不是喜好概率','不是因果影响',
    '历史交互值','保留相似度','×','贡献','接口原值：0.3','按4位小数舍入'])assert.ok(html.includes(text),text);
  assert.equal((html.match(/<li>/g)||[]).length,3);
  assert.ok(html.indexOf('历史i0001')<html.indexOf('历史i0002'));
  assert.ok(!html.includes('NaN')&&!html.includes('undefined')&&!html.includes('100%'));
});
test('fewer than three actual sources never implies three or missing contribution',()=>{
  const e=evidence();e.sources=e.sources.slice(0,2);e.positive_contribution_count=2;
  e.raw_score=e.reconstructed_score=e.displayed_contribution_sum=.5;e.omitted_contribution_sum=0;
  const html=view.card(row(e));assert.equal((html.match(/<li>/g)||[]).length,2);
  assert.ok(html.includes('展示2项来源'));assert.ok(html.includes('未展示0项贡献合计'));
});
test('all non-supported statuses explicitly avoid fabricated personalized sources',()=>{
  for(const [status,label] of [['no_history','无历史'],['no_positive_contribution','无正贡献'],['new_content','新内容 · 零分补位']]){
    const html=view.card(row(evidence(status)));assert.ok(html.includes(label),status);
    assert.ok(html.includes('没有可展示的正贡献来源'));assert.equal((html.match(/<li>/g)||[]).length,0);
    assert.ok(!html.includes('解释明细不可用'));
    if(status==='new_content')assert.ok(html.includes('尚未进入协同模型'));
  }
});
test('missing unknown or malformed evidence is unavailable rather than invented zero history',()=>{
  for(const value of [undefined,null,{}, {...evidence(),status:'unknown'}, {...evidence(),protocol:'other'},
    {...evidence(),sources:null},{...evidence(),model:'mf'},{...evidence(),model_topk:null}]){
    const html=view.card({...row(evidence()),evidence:value});
    const unavailable=view.evidence(value,'i0060');
    assert.ok(unavailable.includes('解释明细不可用'));assert.ok(unavailable.includes('不代表没有历史'));
    assert.ok(!unavailable.includes('<details'));assert.ok(!unavailable.includes('协同评分有依据'));
    assert.ok(!html.includes('NaN'));
  }
});
test('nonfinite and coerced numbers never enter evidence or numeric output',()=>{
  for(const value of [null,undefined,'0',true,NaN,Infinity,-Infinity]){
    assert.equal(view.number(value),'未提供');
    assert.ok(view.evidence({...evidence(),raw_score:value},'i0060').includes('解释明细不可用'));
  }
  for(const value of [-1,1.5,Number.MAX_SAFE_INTEGER+1]){
    assert.ok(view.evidence({...evidence(),history_count:value},'i0060').includes('解释明细不可用'));
  }
});
test('invalid products totals source order duplication and self-reference are rejected',()=>{
  const mutations=[e=>e.sources[0].contribution=.9,e=>e.sources.reverse(),e=>e.sources[1].item_id=e.sources[0].item_id,
    e=>e.sources[0].item_id='i0060',e=>e.displayed_contribution_sum=.9,e=>e.omitted_contribution_sum=0,
    e=>e.reconstructed_score=.1,e=>e.score_residual=.1,e=>e.positive_contribution_count=0,
    e=>e.sources.push(source('i0004',.01)),e=>e.status='no_history',e=>e.sources[0].title=null,
    e=>{e.sources[0].interaction=1e308;e.sources[0].similarity=1e308;}];
  for(const mutate of mutations){const e=evidence();mutate(e);assert.ok(view.evidence(e,'i0060').includes('解释明细不可用'));}
});
test('tiny values and signed residual retain raw API numbers without negative contributions',()=>{
  const e=evidence();e.sources=[source('i0001',1e-12)];e.positive_contribution_count=1;
  e.raw_score=1.0001e-12;e.reconstructed_score=e.displayed_contribution_sum=1e-12;
  e.omitted_contribution_sum=0;e.score_residual=e.raw_score-e.reconstructed_score;
  assert.ok(view.card(row(e)).includes('1e-12'));
  assert.ok(view.card(row(e)).includes(`接口原值：${e.score_residual}`));
  e.raw_score=.9999e-12;e.score_residual=e.raw_score-e.reconstructed_score;
  assert.ok(view.card(row(e)).includes(`接口原值：${e.score_residual}`));
  assert.ok(e.score_residual<0);assert.equal(view.number(0).includes('>0</span>'),true);
});
test('raw value stays available when six-digit formatting rounds a large value',()=>{
  const output=view.number(1234567.890123);
  assert.ok(output.includes('接口原值：1234567.890123'));assert.ok(output.includes('1234570'));
  assert.ok(view.number(-2.5332e-6).includes('-0.0000025332'));
});
test('all external text including attribute-breaking IDs is escaped without links or handlers',()=>{
  const malicious='</summary><img src=x onerror="alert(1)">&\'';
  const e=evidence();e.sources[0].title=malicious;e.sources[0].item_id=malicious;
  const item={...row(e),title:malicious,category:malicious,reason:malicious,item_id:'" onclick="alert(1)'};
  const html=view.card(item);
  assert.ok(html.includes('&lt;img'));assert.ok(html.includes('&quot; onclick=&quot;'));
  assert.ok(!html.includes('<img'));assert.ok(!html.includes('<a '));assert.ok(!html.includes(' onclick="'));
  assert.equal((html.match(/<summary>/g)||[]).length,2);
});
test('render keeps server ranking unchanged and does not mutate frozen input',()=>{
  const items=[{...row(evidence('no_history')),title:'先返回',item_id:'i0060'},
    {...row(evidence()),title:'后返回',item_id:'i0059'}];
  const before=JSON.stringify(items);
  function freeze(value){if(value&&typeof value==='object'){Object.freeze(value);for(const item of Object.values(value))freeze(item);}}
  freeze(items);const output=view.render(items);
  assert.ok(output.indexOf('先返回')<output.indexOf('后返回'));assert.equal(JSON.stringify(items),before);
  assert.equal(view.render([]),'');
});
test('raw numeric text is available without hover or extra numeric tab stops',()=>{
  const e=evidence();e.sources=[source('i<raw>',.123456789012345)];e.positive_contribution_count=1;
  e.raw_score=e.reconstructed_score=e.displayed_contribution_sum=e.sources[0].contribution;e.omitted_contribution_sum=0;
  const output=view.card(row(e)),raw=output.split('<details class="evidence-raw">')[1];
  assert.ok(raw.includes('查看接口原始数值（i0060）'));assert.ok(raw.includes('<dd>0.123456789012345</dd>'));
  assert.ok(raw.includes('0.123456789012345 / 0.123456789012345'));
  assert.ok(raw.includes('来源 i&lt;raw&gt;'));assert.ok(!raw.includes('<raw>'));
  assert.ok(output.includes('<h3 class="t">推荐资料</h3>'));assert.ok(!output.includes('tabindex'));
  assert.ok(!output.includes('悬停可查看'));
});
test('native details contain explicit candidate identifier and no default expansion',()=>{
  const output=view.card(row(evidence()));
  assert.ok(output.includes('<details class="recommendation-evidence">'));
  assert.ok(output.includes('查看评分依据（i0060）'));assert.ok(output.includes('<dl class="evidence-totals">'));
  assert.ok(!output.includes(' open'));assert.ok(!output.includes('<table'));
});
if(process.argv.includes('--stdin')){
  const groups=JSON.parse(fs.readFileSync(0,'utf8'));
  let rendered=0;const states=new Set();
  for(const rows of groups){
    const before=JSON.stringify(rows),output=view.render(rows);let previous=-1;
    for(const item of rows){
      const card=view.card(item);assert.ok(!card.includes('解释明细不可用'),item.item_id);
      const position=output.indexOf(card,previous+1);assert.ok(position>previous);previous=position;
      states.add(item.evidence.status);rendered++;
    }
    assert.equal(JSON.stringify(rows),before);
  }
  assert.ok(rendered>0);console.log(JSON.stringify({rendered,states:[...states].sort()}));
}else{
  for(const [name,call] of tests){call();console.log('OK '+name);}console.log(`${tests.length} recommendation view scenarios passed`);
}
