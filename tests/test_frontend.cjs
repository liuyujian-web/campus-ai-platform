// Run with: node tests/test_frontend.cjs (no browser packages required).
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const html = fs.readFileSync(path.join(__dirname, "../app/static/index.html"), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const elements = new Map();
const element = selector => {
  if (!elements.has(selector)) elements.set(selector, {value: "", innerHTML: "", textContent: "",disabled:false,
    setAttribute(name,value){this[name]=value;},focus(){}});
  return elements.get(selector);
};
element("#uid").value = "u0100";
element("#txt").value = "图书馆一起自习 <img src=x onerror=alert(1)>";
element("#k").value = "10";
const requests = [];
const malicious = '<img src=x onerror=alert(1)>"&';
const alerts = [];
let review = false;
let blocked = false;
const blockedText = '😀中性前文'.repeat(10) + malicious + '后文';
const moderation = () => ({source: review ? 'fallback_mock' : 'mock', status: review ? 'review_required' : 'complete', attempts: review ? 3 : 1});
const context = vm.createContext({
  document: {querySelector: element},
  setInterval: () => {},
  setTimeout, clearTimeout, AbortController, TypeError,
  alert: message => alerts.push(message),
  fetch: async (url, options) => {
    requests.push({url, options});
    let data;
    if (url === "/api/publish") data = {audit: {label: blocked ? "privacy" : "normal", confidence: 0.62, evidence: blocked ? malicious : ''}, moderation: moderation(), published: !review && !blocked, item_id: review || blocked ? null : "p00000001"};
    else if (url === "/api/stats") data = {users: 320, items: 61, interactions: 5290, llm_model: "mock"};
    else if (url.startsWith("/api/recommend")) data = [{title: malicious, category: malicious, score: 0, reason: malicious}];
    else if (url.startsWith("/api/audit")) data = [{text: blocked ? blockedText : malicious, label: blocked ? "privacy" : "normal", confidence: 0.62, evidence: blocked ? malicious : '', moderation: moderation()}];
    else throw Error("Unexpected URL: " + url);
    return {ok: true, json: async () => data};
  },
});

(async () => {
  vm.runInContext(fs.readFileSync(path.join(__dirname,'../app/static/recommendation_view.js'),'utf8'),context);
  vm.runInContext(script, context);
  await vm.runInContext("publish()", context);
  const publication = requests.find(request => request.url === "/api/publish");
  const body = JSON.parse(publication.options.body);
  assert.equal(body.user_id, "u0100");
  assert.ok(body.text.includes("<img"));
  assert.equal(element("#txt").value, "");
  assert.ok(element("#stat").textContent.includes("61 内容"));
  for (const selector of ["#auditBox", "#recs", "#logs"]) {
    assert.ok(!element(selector).innerHTML.includes("<img"), selector);
    assert.ok(element(selector).innerHTML.includes("&lt;img"), selector);
  }
  assert.equal(alerts.length, 0);
  review = true;
  element('#txt').value = '保留原文稍后重试';
  await vm.runInContext('publish()', context);
  assert.equal(element('#txt').value, '保留原文稍后重试');
  assert.ok(element('#auditBox').innerHTML.includes('离线降级参考，未发布'));
  assert.ok(element('#auditBox').innerHTML.includes('尚未完成审核'));
  assert.ok(!element('#auditBox').innerHTML.includes('已拦截'));
  assert.ok(element('#logs').innerHTML.includes('尝试3次'));
  assert.ok(!element('#logs').innerHTML.includes('<img'));
  review = false;
  blocked = true;
  element('#txt').value = blockedText;
  await vm.runInContext('publish()', context);
  assert.equal(element('#txt').value, blockedText);
  assert.ok(element('#auditBox').innerHTML.includes('已拦截'));
  for (const selector of ['#auditBox', '#logs']) {
    assert.ok(element(selector).innerHTML.includes('<mark>&lt;img'));
    assert.ok(element(selector).innerHTML.includes('后文'));
    assert.ok(!element(selector).innerHTML.includes('<img'));
  }
  const render = (text, evidence, label = 'privacy') => vm.runInContext(
    `evidenceSource(${JSON.stringify(text)},${JSON.stringify({label,evidence})})`, context);
  const source = '😀前文' + '中性内容'.repeat(12) + malicious + '后文' + malicious;
  const located = render(source, malicious);
  assert.equal((located.match(/<mark>/g) || []).length, 1);
  assert.ok(located.includes('<mark>&lt;img'));
  assert.ok(located.includes('后文'));
  assert.ok(located.includes('原文首处引用'));
  assert.ok(!located.includes('<img'));
  assert.ok(render('引文不在这里', '缺失').includes('引用未定位'));
  assert.ok(!render('引文不在这里', '缺失').includes('<mark>'));
  assert.ok(!render('正常内容', '', 'normal').includes('<mark>'));
  assert.ok(render('空格\n证据', '空格\n证据').includes('<mark>空格\n证据</mark>'));
  assert.ok(!render('e\u0301', 'é').includes('<mark>'));
  console.log("Frontend publication, fallback drafts, exact quote highlighting, and HTML escaping: OK");
})().catch(error => { console.error(error); process.exitCode = 1; });
