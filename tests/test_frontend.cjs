// Run with: node tests/test_frontend.cjs (no browser packages required).
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const html = fs.readFileSync(path.join(__dirname, "../app/static/index.html"), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const elements = new Map();
const element = selector => {
  if (!elements.has(selector)) elements.set(selector, {value: "", innerHTML: "", textContent: ""});
  return elements.get(selector);
};
element("#uid").value = "u0100";
element("#txt").value = "图书馆一起自习 <img src=x onerror=alert(1)>";
element("#k").value = "10";
const requests = [];
const malicious = '<img src=x onerror=alert(1)>"&';
const alerts = [];
let review = false;
const moderation = () => ({source: review ? 'fallback_mock' : 'mock', status: review ? 'review_required' : 'complete', attempts: review ? 3 : 1});
const context = vm.createContext({
  document: {querySelector: element},
  setInterval: () => {},
  alert: message => alerts.push(message),
  fetch: async (url, options) => {
    requests.push({url, options});
    let data;
    if (url === "/api/publish") data = {audit: {label: "normal", confidence: 0.62, evidence: malicious}, moderation: moderation(), published: !review, item_id: review ? null : "p00000001"};
    else if (url === "/api/stats") data = {users: 320, items: 61, interactions: 5290, llm_model: "mock"};
    else if (url.startsWith("/api/recommend")) data = [{title: malicious, category: malicious, score: 0, reason: malicious}];
    else if (url.startsWith("/api/audit")) data = [{text: malicious, label: "normal", confidence: 0.62, evidence: malicious, moderation: moderation()}];
    else throw Error("Unexpected URL: " + url);
    return {ok: true, json: async () => data};
  },
});

(async () => {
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
  console.log("Frontend publication, fallback draft preservation, and HTML escaping: OK");
})().catch(error => { console.error(error); process.exitCode = 1; });
