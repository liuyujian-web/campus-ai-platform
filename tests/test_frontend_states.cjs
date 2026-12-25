// Deterministic fetch/DOM state checks; no browser or third-party packages.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const html=fs.readFileSync(path.join(__dirname,'../app/static/index.html'),'utf8');
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const ok=data=>({ok:true,status:200,json:async()=>data});
const published=()=>({audit:{label:'normal',confidence:.6,evidence:''},
  moderation:{source:'mock',status:'complete',attempts:1},published:true,item_id:'p00000001'});
const card=title=>({title,category:'课程资料',score:0,reason:'暂无依据'});
const deferred=()=>{let resolve,reject;const promise=new Promise((a,b)=>{resolve=a;reject=b;});return {promise,resolve,reject};};
const flush=()=>new Promise(resolve=>setImmediate(resolve));

async function harness(initialRoute=null,loadView=true){
  const nodes=new Map(),requests=[],timers=new Map();let timerId=0,focused=null;
  const element=selector=>{if(!nodes.has(selector))nodes.set(selector,{value:'',innerHTML:'',textContent:'',disabled:false,
    setAttribute(name,value){this[name]=value;},focus(){focused=selector;}});return nodes.get(selector);};
  element('#uid').value='u0100';element('#k').value='10';element('#txt').value='今晚图书馆一起学习';
  const h={nodes,requests,timers,element,route:initialRoute,get focused(){return focused;}};
  const defaults=url=>url==='/api/stats'?{users:320,items:60,interactions:5290,llm_model:'mock'}:
    url.startsWith('/api/audit')?[]:url.startsWith('/api/recommend')?[card('初始推荐')]:
    url==='/api/login'?{user_id:'u0100',name:'用户0100'}:published();
  h.context=vm.createContext({document:{querySelector:element},AbortController,TypeError,
    setInterval:()=>{},setTimeout:callback=>{timers.set(++timerId,callback);return timerId;},
    clearTimeout:id=>timers.delete(id),
    fetch:async(url,options)=>{requests.push({url,options});return h.route?await h.route(url,options):ok(defaults(url));},
    alert:()=>{throw Error('Blocking alerts must not be used');}});
  h.run=code=>vm.runInContext(code,h.context);
  h.defaults=defaults;
  if(loadView)h.run(fs.readFileSync(path.join(__dirname,'../app/static/recommendation_view.js'),'utf8'));
  h.run(script);await flush();
  return h;
}

const tests=[];const test=(name,call)=>tests.push([name,call]);
test('pending publication sends only one POST and restores button',async()=>{
  const h=await harness(),pending=deferred();h.route=(url)=>url==='/api/publish'?pending.promise:ok(h.defaults(url));
  const first=h.run('publish()');await h.run('publish()');
  assert.equal(h.requests.filter(x=>x.url==='/api/publish').length,1);
  assert.equal(h.element('#publishBtn').disabled,true);
  pending.resolve(ok(published()));await first;
  assert.equal(h.element('#publishBtn').disabled,false);assert.equal(h.element('#txt').value,'');
  assert.match(h.element('#publishStatus').textContent,/已发布/);
});
test('editing draft while pending is not erased by success',async()=>{
  const h=await harness(),pending=deferred();h.route=url=>url==='/api/publish'?pending.promise:ok(h.defaults(url));
  const task=h.run('publish()');h.element('#txt').value='下一份草稿 <保留>';
  pending.resolve(ok(published()));await task;assert.equal(h.element('#txt').value,'下一份草稿 <保留>');
});
test('changing user during publication preserves draft and labels original owner',async()=>{
  const h=await harness(),pending=deferred();h.route=url=>url==='/api/publish'?pending.promise:ok(h.defaults(url));
  const task=h.run('publish()');h.element('#uid').value='u0200';h.run('userChanged()');
  pending.resolve(ok(published()));await task;
  assert.equal(h.element('#txt').value,'今晚图书馆一起学习');assert.match(h.element('#auditBox').innerHTML,/u0100 审核结果/);
});
test('successful publish is not relabeled failed when all follow-up GETs fail',async()=>{
  const h=await harness();h.route=url=>url==='/api/publish'?ok(published()):Promise.reject(new TypeError('network'));
  await h.run('publish()');
  assert.match(h.element('#publishStatus').textContent,/已发布.*部分列表刷新失败/);
  assert.doesNotMatch(h.element('#publishStatus').textContent,/提交结果未确认/);
  assert.match(h.element('#auditBox').innerHTML,/已发布/);assert.equal(h.element('#txt').value,'');
  h.route=null;await h.run('Promise.all([logs(),stats(),rec()])');
  assert.equal(h.requests.filter(x=>x.url==='/api/publish').length,1);
  assert.match(h.element('#logsStatus').textContent,/已加载0条/);
});
test('failed POST preserves draft, avoids automatic replay and allows manual recovery',async()=>{
  const h=await harness();h.route=url=>url==='/api/publish'?Promise.reject(new TypeError('private-host')):ok(h.defaults(url));
  await h.run('publish()');assert.equal(h.element('#txt').value,'今晚图书馆一起学习');
  assert.match(h.element('#publishStatus').textContent,/提交结果未确认.*不会自动重发/);
  assert.doesNotMatch(h.element('#publishStatus').textContent,/private-host/);
  assert.equal(h.requests.filter(x=>x.url==='/api/publish').length,1);assert.equal(h.element('#publishBtn').disabled,false);
  h.route=null;await h.run('publish()');assert.equal(h.requests.filter(x=>x.url==='/api/publish').length,2);
});
test('POST timeout aborts client wait without claiming server rollback',async()=>{
  const h=await harness();h.route=(url,options)=>url==='/api/publish'?new Promise((resolve,reject)=>{
    options.signal.addEventListener('abort',()=>{const error=Error('aborted');error.name='AbortError';reject(error);});
  }):ok(h.defaults(url));
  const task=h.run('publish()');assert.equal(h.timers.size,1);[...h.timers.values()][0]();await task;
  assert.match(h.element('#publishStatus').textContent,/超时.*不会自动重发/);assert.equal(h.element('#publishBtn').disabled,false);
  assert.equal(h.timers.size,0);assert.equal(h.element('#txt').value,'今晚图书馆一起学习');
});
test('422 arrays and non-JSON responses use readable inline errors',async()=>{
  const h=await harness();h.route=()=>({ok:false,status:422,json:async()=>({detail:[{msg:'private-details'}]})});
  await h.run('publish()');assert.match(h.element('#publishStatus').textContent,/输入校验未通过/);
  assert.doesNotMatch(h.element('#publishStatus').textContent,/object Object|private-details/);
  h.route=()=>({ok:false,status:502,json:async()=>{throw Error('<html>private</html>');}});
  await h.run('rec()');assert.match(h.element('#recStatus').textContent,/无法识别的数据/);
  assert.doesNotMatch(h.element('#recs').innerHTML,/private/);
});
test('old recommendation success and failure cannot replace newer choice',async()=>{
  const h=await harness(),first=deferred(),second=deferred();let count=0;
  h.route=()=>++count===1?first.promise:second.promise;
  const old=h.run('rec()');h.element('#k').value='20';h.run('selectionChanged()');const latest=h.run('rec()');
  second.resolve(ok([card('新选择结果')]));await latest;first.resolve(ok([card('旧选择结果')]));await old;
  assert.match(h.element('#recs').innerHTML,/新选择结果/);assert.doesNotMatch(h.element('#recs').innerHTML,/旧选择结果/);
  assert.equal(h.element('#recs')['aria-busy'],'false');assert.equal(h.element('#recBtn').disabled,false);
  const stale=deferred();h.route=()=>stale.promise;const outdated=h.run('rec()');
  h.element('#uid').value='u0200';h.run('userChanged()');h.route=()=>ok([]);await h.run('rec()');
  stale.reject(new TypeError('old-error'));await outdated;
  assert.match(h.element('#recStatus').textContent,/u0200.*返回0条/);assert.doesNotMatch(h.element('#recStatus').textContent,/失败/);
});
test('stale login cannot label a newly selected user',async()=>{
  const h=await harness(),pending=deferred();h.route=()=>pending.promise;const task=h.run('login()');
  h.element('#uid').value='u0200';h.run('userChanged()');pending.resolve(ok({name:'用户0100'}));await task;
  assert.doesNotMatch(h.element('#who').textContent,/当前：用户0100/);assert.equal(h.element('#loginBtn').disabled,false);
});
test('latest stats/logs win and GET failure preserves last successful data',async()=>{
  for(const kind of ['stats','logs']){
    const h=await harness(),old=deferred();h.route=()=>old.promise;const task=h.run(`${kind}()`);
    const data=kind==='stats'?{users:320,items:99,interactions:1,llm_model:'mock'}:[];
    h.route=()=>ok(data);await h.run(`${kind}()`);
    old.reject(new TypeError('old'));await task;
    const selector=kind==='stats'?'#stat':'#logs',status=kind==='stats'?'#statsStatus':'#logsStatus';
    const content=kind==='stats'?h.element(selector).textContent:h.element(selector).innerHTML;
    h.route=()=>Promise.reject(new TypeError('new'));await h.run(`${kind}()`);
    assert.equal(kind==='stats'?h.element(selector).textContent:h.element(selector).innerHTML,content);
    assert.match(h.element(status).textContent,/显示上次成功结果/);
  }
});
test('client validation counts Unicode codepoints and never silently drops invalid input',async()=>{
  const h=await harness();h.element('#txt').value=' 三字短 ';await h.run('publish()');
  assert.equal(h.requests.filter(x=>x.url==='/api/publish').length,0);assert.match(h.element('#publishStatus').textContent,/4–2000/);
  h.element('#txt').value='😀'.repeat(2000);await h.run('publish()');
  assert.equal(h.requests.filter(x=>x.url==='/api/publish').length,1);
  h.element('#txt').value='😀'.repeat(2001);await h.run('publish()');assert.equal(h.requests.filter(x=>x.url==='/api/publish').length,1);
  h.element('#uid').value='';await h.run('rec()');assert.equal(h.element('#recBtn').disabled,false);
});
test('markup provides explicit controls and local status/empty states',async()=>{
  for(const id of ['uid','txt','k'])assert.ok(html.includes(`for="${id}"`));
  for(const id of ['publishStatus','recStatus','statsStatus','logsStatus'])assert.ok(html.includes(`id="${id}" class="feedback" role="status"`));
  assert.ok(html.includes('<textarea id="txt"'));assert.ok(!script.includes('alert('));
  const h=await harness();assert.match(h.element('#logs').innerHTML,/暂无审核记录/);
  assert.equal(h.timers.size,0);
});
test('startup GET failures are handled locally and can be retried',async()=>{
  const h=await harness(()=>Promise.reject(new TypeError('offline')));
  assert.match(h.element('#statsStatus').textContent,/统计刷新失败/);
  assert.match(h.element('#logsStatus').textContent,/审核记录刷新失败/);
  assert.equal(h.element('#statsBtn').disabled,false);assert.equal(h.element('#logsBtn').disabled,false);
  h.route=null;await h.run('Promise.all([stats(),logs()])');
  assert.match(h.element('#statsStatus').textContent,/统计已更新/);assert.match(h.element('#logs').innerHTML,/暂无审核记录/);
});
test('unknown user and unavailable recommendation remain readable without raw backend detail',async()=>{
  const h=await harness();h.route=()=>({ok:false,status:404,json:async()=>({detail:'private exception'})});
  await h.run('login()');assert.match(h.element('#who').textContent,/用户不存在/);
  h.route=()=>({ok:false,status:503,json:async()=>({detail:'private database path'})});
  await h.run('rec()');assert.match(h.element('#recStatus').textContent,/服务或存储暂不可用/);
  assert.doesNotMatch(h.element('#recStatus').textContent,/private database/);
});
test('superseding a post-publish refresh is not reported as a refresh failure',async()=>{
  const h=await harness(),old=deferred();let count=0;
  h.route=url=>url.startsWith('/api/recommend')&&++count===1?old.promise:ok(h.defaults(url));
  const task=h.run('publish()');await flush();
  h.element('#k').value='20';h.run('selectionChanged()');await h.run('rec()');
  old.resolve(ok([card('旧条数结果')]));await task;
  assert.match(h.element('#publishStatus').textContent,/已发布/);
  assert.doesNotMatch(h.element('#publishStatus').textContent,/刷新失败/);
  assert.match(h.element('#recStatus').textContent,/请求20条/);
});
test('invalid fields are described and first invalid field receives focus without a POST',async()=>{
  const h=await harness();h.element('#uid').value='';h.element('#txt').value='短文';await h.run('publish()');
  assert.equal(h.focused,'#uid');assert.equal(h.element('#uid')['aria-invalid'],'true');
  assert.equal(h.element('#txt')['aria-invalid'],'true');assert.match(h.element('#textError').textContent,/4–2000/);
  assert.equal(h.requests.filter(x=>x.url==='/api/publish').length,0);assert.equal(h.element('#txt').value,'短文');
  h.element('#uid').value='u0100';h.run('userChanged()');assert.equal(h.element('#uid')['aria-invalid'],'false');
  assert.equal(h.element('#uidError').textContent,'');await h.run('publish()');assert.equal(h.focused,'#txt');
  h.element('#txt').value='修改后的草稿';h.run("clearFieldError('#txt','#textError')");
  assert.equal(h.element('#txt')['aria-invalid'],'false');assert.equal(h.element('#textError').textContent,'');
});
test('invalid login and manual recommendation focus user but background recommendation does not',async()=>{
  const h=await harness();h.element('#uid').value='';h.element('#txt').focus();await h.run('rec(false)');
  assert.equal(h.focused,'#txt');await h.run('rec()');assert.equal(h.focused,'#uid');
  h.element('#txt').focus();await h.run('login()');assert.equal(h.focused,'#uid');
  assert.equal(h.element('#uid')['aria-invalid'],'true');
});
test('network failures and background stats never move focus; manual stats restores announcements',async()=>{
  const h=await harness();h.element('#txt').focus();h.route=()=>Promise.reject(new TypeError('offline'));
  await h.run('Promise.all([stats(false),logs(),rec(false)])');assert.equal(h.focused,'#txt');
  assert.equal(h.element('#statsStatus')['aria-live'],'off');assert.match(h.element('#statsStatus').textContent,/失败/);
  h.route=null;await h.run('stats()');assert.equal(h.element('#statsStatus')['aria-live'],'polite');
  assert.equal(h.focused,'#txt');await h.run('stats(false)');assert.equal(h.element('#statsStatus')['aria-live'],'off');
  const pending=deferred();h.route=()=>pending.promise;h.element('#statsBtn').focus();
  const task=h.run('stats(false)');assert.equal(h.element('#statsBtn').disabled,false);
  pending.resolve(ok(h.defaults('/api/stats')));await task;assert.equal(h.focused,'#statsBtn');
});
test('forms use native submit while multiline text has no custom Enter interception',async()=>{
  assert.match(html,/<form id="identityForm" onsubmit="event.preventDefault\(\);login\(\);" novalidate>/);
  assert.match(html,/<form id="publishForm" onsubmit="event.preventDefault\(\);publish\(\);" novalidate>/);
  assert.match(html,/<button type="submit" id="loginBtn">/);assert.match(html,/<button type="submit" id="publishBtn">/);
  const textarea=html.match(/<textarea[^>]*>/)[0];assert.doesNotMatch(textarea,/onkey/);
  assert.match(script,/setInterval\(\(\)=>\{if\(!state.statsBusy\)stats\(false\)/);
});
test('missing recommendation renderer gives a recoverable message instead of a raw ReferenceError',async()=>{
  const h=await harness(null,false);await h.run('rec()');
  assert.match(h.element('#recStatus').textContent,/推荐显示组件未加载/);
  assert.doesNotMatch(h.element('#recStatus').textContent,/ReferenceError|not defined/);
  assert.equal(h.element('#recBtn').disabled,false);
});
(async()=>{for(const [name,call] of tests){await call();console.log('OK '+name);}console.log(`${tests.length} frontend state scenarios passed`);})()
  .catch(error=>{console.error(error);process.exitCode=1;});
