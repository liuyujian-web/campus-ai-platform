"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈
"""
import os
import sqlite3
import sys
from threading import RLock
import time
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402
from store import PublicationStore  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = D.load_all(os.path.join(BASE, "data"))
N_U, N_I = len(DATA["users"]), len(DATA["items"])
R = D.build_matrix(DATA["inter"], N_U, N_I)
W = np.zeros((N_U, N_U), dtype=np.float32)
for a, b, w in D.social_edges(DATA["social"], N_U):
    W[a, b] = W[b, a] = w

app = FastAPI(title="Campus Rec & Moderation")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")
ENGINE = {"rec": None, "llm": llm_client.LLMClient(), "cache": {}, "audit": []}
STORE = PublicationStore(os.getenv("CAMPUS_DB_PATH", os.path.join(BASE, "runtime", "campus.sqlite3")))
STATE_LOCK = RLock()


class PublishBody(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    user_id: str = Field(min_length=1, max_length=32, strict=True)
    text: str = Field(min_length=4, max_length=2000, strict=True)
    category: Literal["课程资料", "社团活动", "二手交易", "失物招领", "讲座信息", "社群动态"] = "社群动态"


@app.on_event("startup")
def _warm():
    t0 = time.time()
    ENGINE["rec"] = RC.ItemKNN(topk=30).fit(R)
    ENGINE["warm_sec"] = round(time.time() - t0, 2)


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.post("/api/login")
def login(body: dict):
    uid = body.get("user_id", "")
    if uid not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    return {"user_id": uid, "name": f"用户{uid[1:]}"}


@app.post("/api/publish")
def publish(body: PublishBody):
    """发布内容: 先过审核, 通过后才进入推荐池。"""
    if body.user_id not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    res = ENGINE["llm"].moderate(body.text)
    item = None
    with STATE_LOCK:
        if res["label"] == "normal":
            try:
                item = STORE.add(body.user_id, body.text, body.category)
            except sqlite3.Error:
                raise HTTPException(503, "publication storage unavailable") from None
            # Persist first; a failed write must not report success or evict the cache.
            ENGINE["cache"].clear()
        ENGINE["audit"].append({"text": body.text, **res})
    return {"audit": res, "published": item is not None,
            "item_id": item["item_id"] if item else None}


@app.get("/api/recommend")
def recommend(user_id: str, k: int = Query(default=10, ge=1, le=100)):
    """给指定用户返回 Top-K 推荐, 并附可核验的理由。"""
    if user_id not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    # Serialize cache reads/writes with publication invalidation in this demo process.
    with STATE_LOCK:
        return _recommend(user_id, k)


def _recommend(user_id, k):
    ck = f"{user_id}:{k}"
    if ck in ENGINE["cache"]:
        return JSONResponse(ENGINE["cache"][ck])
    i = int(user_id[1:]) - 1
    S = ENGINE["rec"].score(R)
    # 过滤掉该用户已经交互过的内容, 只保留未读候选
    # Stable descending order gives tied scores a reproducible item order.
    cand = [j for j in np.argsort(-S[i], kind="stable") if R[i, j] == 0]
    # Positive collaborative scores rank first. New posts have no learned score:
    # among zero-score candidates, use newest online posts before baseline ties.
    ranked = [(float(S[i, j]), 1, index, DATA["items"][j], False)
              for index, j in enumerate(cand)]
    ranked.extend((0.0, 0, index, item, True)
                  for index, item in enumerate(STORE.list_items()))
    ranked.sort(key=lambda entry: (-entry[0], entry[1], entry[2]))
    out = []
    for score, _, _, it, is_new in ranked[:k]:
        if is_new:
            reason = "社群新发布内容，尚无交互记录，作为新内容补位推荐。"
        else:
            reason = ENGINE["llm"].explain(
                user_id, it["title"], f"与你关注方向相近的《{it['category']}》内容")
        out.append({"item_id": it["item_id"], "title": it["title"],
                    "category": it["category"], "score": round(score, 4),
                    "reason": reason})
    ENGINE["cache"][ck] = out
    return JSONResponse(out)


@app.get("/api/audit")
def audit(limit: int = 20):
    with STATE_LOCK:
        return ENGINE["audit"][-limit:]


@app.get("/api/stats")
def stats():
    return {"users": N_U, "items": N_I + STORE.count(), "interactions": len(DATA["inter"]),
            "llm_backend": ENGINE["llm"].backend, "llm_model": ENGINE["llm"].model,
            "warm_sec": ENGINE.get("warm_sec"), "cache_size": len(ENGINE["cache"])}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
