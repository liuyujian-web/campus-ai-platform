"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈
"""
import os
import sqlite3
import sys
from threading import RLock
import time

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import data as D  # noqa: E402
from ml import llm_client  # noqa: E402
import recommend as RC  # noqa: E402
from recommendation_explanations import ItemKNNEvidence, new_content_explanation  # noqa: E402
from ml.moderation_contract import ModerationContractError, ModerationUnavailableError, locate_moderation_evidence  # noqa: E402
from ml.moderation_policy import ModerationPolicy, ModerationExecutionError, run_moderation  # noqa: E402
from store import PublicationStore  # noqa: E402
from recommendation_cache import RecommendationCache  # noqa: E402
from schemas import (  # noqa: E402
    AuditRecord, AuditResult, ErrorResponse, LoginBody, LoginResponse,
    PublishBody, PublishResponse, Recommendation, StatsResponse, ModerationExecution,
)

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = D.load_all(os.path.join(BASE, "data"))
N_U, N_I = len(DATA["users"]), len(DATA["items"])
R = D.build_matrix(DATA["inter"], N_U, N_I)
W = np.zeros((N_U, N_U), dtype=np.float32)
for a, b, w in D.social_edges(DATA["social"], N_U):
    W[a, b] = W[b, a] = w

app = FastAPI(title="Campus Rec & Moderation", version="0.5.1",
              description="本机教学演示：用户编号用于选择用户，不构成身份认证。")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")
ENGINE = {"rec": None, "llm": llm_client.LLMClient(), "cache": RecommendationCache.from_env(), "audit": []}
ENGINE['moderation_policy'] = ModerationPolicy.from_env()
STORE = PublicationStore(os.getenv("CAMPUS_DB_PATH", os.path.join(BASE, "runtime", "campus.sqlite3")))
STATE_LOCK = RLock()


USER_NOT_FOUND = {404: {"model": ErrorResponse, "description": "Unknown user ID."}}


@app.on_event("startup")
def _warm():
    t0 = time.time()
    model = RC.ItemKNN(topk=30).fit(R)
    with STATE_LOCK:
        ENGINE['rec'] = model
        ENGINE['cache'].invalidate('model_refresh')
        ENGINE['warm_sec'] = round(time.time()-t0,2)


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.post("/api/login", response_model=LoginResponse, responses=USER_NOT_FOUND)
def login(body: LoginBody):
    uid = body.user_id
    if uid not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    return {"user_id": uid, "name": f"用户{uid[1:]}"}


@app.post("/api/publish", response_model=PublishResponse, responses={
    **USER_NOT_FOUND,
    502: {"model": ErrorResponse, "description": "Invalid moderation structure or quote absent from source; no publication persisted."},
    503: {"model": ErrorResponse, "description": "Moderation backend or publication storage unavailable."},
})
def publish(body: PublishBody):
    """发布内容: 先过审核, 通过后才进入推荐池。"""
    if body.user_id not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    try:
        outcome = run_moderation(ENGINE['llm'],body.text,ENGINE['moderation_policy'])
        res = AuditResult.model_validate(outcome['audit']).model_dump()
        locate_moderation_evidence(body.text,res)
        execution = ModerationExecution.model_validate(outcome['moderation']).model_dump()
    except ModerationExecutionError as error:
        raise HTTPException(error.status_code,str(error),headers={
            'X-Moderation-Attempts':str(error.execution['attempts']),
            'X-Moderation-Retries':str(error.execution['attempts']-1),
            'X-Moderation-Fallback-Attempts':str(error.execution['fallback_attempts'])}) from None
    except (ValidationError, ModerationContractError):
        raise HTTPException(502, "invalid moderation response") from None
    except ModerationUnavailableError:
        raise HTTPException(503,'moderation unavailable') from None
    item = None
    with STATE_LOCK:
        if res['label']=='normal' and execution['status']=='complete':
            try:
                item = STORE.add(body.user_id, body.text, body.category)
            except sqlite3.Error:
                raise HTTPException(503, "publication storage unavailable") from None
            # Persist first; a failed write must not report success or evict the cache.
            ENGINE["cache"].invalidate('publication')
        ENGINE["audit"].append({"text": body.text, **res,'moderation':execution})
    return {"audit": res, 'moderation':execution, "published": item is not None,
            "item_id": item["item_id"] if item else None}


@app.get("/api/recommend", response_model=list[Recommendation], responses={
    **USER_NOT_FOUND, 503: {"model": ErrorResponse, "description": "Recommendation evidence or publication storage unavailable."},
})
def recommend(user_id: str = Query(min_length=1, max_length=32),
              k: int = Query(default=10, ge=1, le=100)):
    """给指定用户返回 Top-K 推荐, 并附可核验的理由。"""
    if user_id not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    # Serialize cache reads/writes with publication invalidation in this demo process.
    with STATE_LOCK:
        try:
            return _recommend(user_id, k)
        except sqlite3.Error:
            raise HTTPException(503,'publication storage unavailable') from None
        except (ValueError,FloatingPointError):
            raise HTTPException(503,'recommendation evidence unavailable') from None


def _recommend(user_id, k):
    # Every hit must first observe a committed database version. Never serve
    # cached content when this read fails, even if its TTL has not expired.
    ENGINE['cache'].synchronize_content_version(STORE.content_version())
    ck = f"{user_id}:{k}"
    cached = ENGINE['cache'].get(ck)
    if cached is not None:
        return cached
    version, online_items = STORE.snapshot_items()
    ENGINE['cache'].synchronize_content_version(version)
    i = int(user_id[1:]) - 1
    try:
        if type(ENGINE['rec']) is not RC.ItemKNN:
            raise ValueError('Unsupported live explanation model.')
        if [row['item_id'] for row in DATA['items']]!=[f'i{j+1:04d}' for j in range(N_I)]:
            raise ValueError('Catalog rows must align with canonical matrix columns.')
        S = ENGINE['rec'].score(R)
        # Identity probes return exactly the kernel used by score(), including
        # its row-wise pruning and tie behavior, without duplicating that code.
        effective = ENGINE['rec'].score(np.eye(N_I,dtype=R.dtype))
        basis = ItemKNNEvidence(R,effective,S,DATA['items'],topk=ENGINE['rec'].topk)
    except (ValueError,FloatingPointError):
        raise HTTPException(503,'recommendation evidence unavailable') from None
    # 过滤掉该用户已经交互过的内容, 只保留未读候选
    # Stable descending order gives tied scores a reproducible item order.
    cand = [j for j in np.argsort(-S[i], kind="stable") if R[i, j] == 0]
    # Positive collaborative scores rank first. New posts have no learned score:
    # among zero-score candidates, use newest online posts before baseline ties.
    ranked = [(float(S[i, j]), 1, index, DATA["items"][j], False, int(j))
              for index, j in enumerate(cand)]
    ranked.extend((0.0, 0, index, item, True, None)
                  for index, item in enumerate(online_items))
    ranked.sort(key=lambda entry: (-entry[0], entry[1], entry[2]))
    out = []
    for score, _, _, it, is_new, column in ranked[:k]:
        if is_new:
            explanation = new_content_explanation(int(np.count_nonzero(R[i])))
        else:
            explanation = basis.explain(i,column)
        out.append({"item_id": it["item_id"], "title": it["title"],
                    "category": it["category"], "score": round(score, 4),
                    **explanation})
    # Validate before caching as well as at the HTTP boundary on cache hits.
    out = [Recommendation.model_validate(row).model_dump() for row in out]
    ENGINE["cache"][ck] = out
    return out


@app.get("/api/audit", response_model=list[AuditRecord])
def audit(limit: int = Query(default=20, ge=1, le=100)):
    with STATE_LOCK:
        return ENGINE["audit"][-limit:]


@app.get("/api/stats", response_model=StatsResponse)
def stats():
    with STATE_LOCK:
        cache = ENGINE['cache'].snapshot()
        return {"users": N_U, "items": N_I + STORE.count(), "interactions": len(DATA["inter"]),
                "llm_backend": ENGINE["llm"].backend, "llm_model": ENGINE["llm"].model,
                "warm_sec": ENGINE.get("warm_sec"), "cache_size":cache['size'],'cache':cache}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
