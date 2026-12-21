"""一键复现全部基线实验, 结果写入 reports/。

用法:
  python ml/train.py --all            # 跑全部
  python ml/train.py --supervised     # 只跑有监督网格搜索
  python ml/train.py --recommend      # 只跑推荐对比
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml import cluster
from ml import data as D
from ml import llm_client
from ml import recommend as RC
from ml import supervised as SV
from ml.text_features import LABELS, prepare_text_features
from ml.text_split import PARTITIONS, describe_text_split, split_text_groups

REPORT_DIR = "reports"


def _dump(name, obj):
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(f"{REPORT_DIR}/{name}.json", "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _md(name, lines):
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(f"{REPORT_DIR}/{name}.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def metrics(y, p, *, classes=None, digits=4):
    acc = float((y == p).mean())
    f1s = []
    for c in set(y) if classes is None else classes:
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    result = {"accuracy": acc, "macro_f1": float(np.mean(f1s))}
    return result if digits is None else {key: round(value, digits) for key, value in result.items()}


def run_supervised(d):
    partitions = split_text_groups(d["texts"])
    audit = describe_text_split(partitions)
    if any(audit['partitions'][part]['missing_labels'] for part in PARTITIONS):
        raise ValueError('Every partition must cover all four task labels; do not retry seeds using scores.')
    tr, va, te = (partitions[part] for part in PARTITIONS)
    Xtr, Xva, ytr, yva, vectorizer = prepare_text_features(tr, va)
    labels = list(LABELS)
    rows, best = [], {}
    def rank(row):
        return row['validation']['macro_f1'], row['validation']['accuracy']

    for name, kw_grid in [("logreg", {"lr": [0.2, 0.5], "l2": [0.001, 0.01, 0.1]}),
                          ("knn", {"k": [3, 5, 9]}),
                          ("nb", {}),
                          ("tree", {"max_depth": [3, 6, 10]})]:
        keys = list(kw_grid)
        for combo in _grid(kw_grid):
            kw = dict(zip(keys, combo))
            t0 = time.time()
            m = SV.MODELS[name](**kw).fit(Xtr, ytr)
            mt = metrics(yva, m.predict(Xva), classes=range(len(LABELS)), digits=None)
            row = {"model": name, "params": kw, "validation": mt,
                   "sec": round(time.time() - t0, 2)}
            rows.append(row)
            # Compare full precision; exact ties retain the first declared grid candidate.
            if name not in best or rank(row) > rank(best[name][0]):
                best[name] = row, m
    chosen = max((row for row, _ in best.values()), key=rank)
    # No test features or predictions are accessed until every selection is locked.
    Xte = vectorizer.transform([row['text'] for row in te])
    yte = np.array([LABELS.index(row['label']) for row in te])
    selected = [{**row, 'test': metrics(yte, model.predict(Xte),
                                      classes=range(len(LABELS)), digits=None)}
                for row, model in best.values()]
    report = {"schema_version": 2, "labels": labels,
              "n_train": len(tr), "n_validation": len(va), "n_test": len(te),
              "split": {"kind": "verbatim_exact_text_groups", "seed": 7,
                        "validation_group_ratio": 0.2, "test_group_ratio": 0.2, **audit},
              "features": {"ngram_range": list(vectorizer.ngram_range),
                           "weighting": vectorizer.weighting, "min_df": vectorizer.min_df,
                           "vocabulary_size": len(vectorizer.feature_names_),
                           "fit_scope": "training rows only"},
              "optimizers": {"logreg": {"version": SV.LOGREG_OPTIMIZER_VERSION,
                                       "objective": "mean cross-entropy + 0.5*l2*sum(w**2)",
                                       "bias_regularized": False, "epochs": 400}},
              "selection": {"scope": "validation only", "primary": "unrounded macro_f1",
                            "secondary": "unrounded accuracy", "ties": "first declared candidate",
                            "refit": False, "selected_model": chosen['model'],
                            "selected_params": chosen['params'],
                            "test_policy": "one evaluation per validation-selected model family; no test ranking"},
              "limitations": ["Only exact text equality is isolated; templates and semantic near-duplicates may overlap.",
                              "Stored-label conflicts remain unresolved; no relabeling or row dropping.",
                              "Corrected logistic regression uses fixed-step training; convergence is not guaranteed for arbitrary data.",
                              "Test results are not used for selection; changing this fixed protocol needs a new holdout."],
              "validation_grid": rows, "selected_models": selected}
    _dump("supervised_grouped", report)
    _md("supervised_grouped", ["# 按相同正文隔离的分类实验", "",
                              f"训练 {len(tr)} / 验证 {len(va)} / 测试 {len(te)} 条；四类固定 Macro-F1。", "",
                              "只以验证集 Macro-F1、Accuracy 依次选参，完全相同则保留网格中首项；"
                              "选择使用未舍入指标。每个模型族仅评估选定的一项测试成绩。", "",
                              f"验证集选定模型：{chosen['model']}，参数 {chosen['params']}。"
                              "不按测试成绩重新排名，不使用训练+验证集重训。", "",
                              "逻辑回归使用平均交叉熵梯度与 L2 正则（偏置不正则化），固定训练 400 轮。", "",
                              "相同正文两两交集为零；近似模板与语义重复未隔离，标签冲突仍待处理。", "",
                              "旧 supervised.json/md 为历史基线，不应与本划分直接比较来证明效果提升。", "",
                              "| 模型 | 验证集选定参数 | 验证 Accuracy | 验证 Macro-F1 | 测试 Accuracy | 测试 Macro-F1 |",
                              "|---|---|---|---|---|---|"] +
                             [f"| {r['model']} | {r['params']} | {r['validation']['accuracy']:.4f} "
                              f"| {r['validation']['macro_f1']:.4f} | {r['test']['accuracy']:.4f} "
                              f"| {r['test']['macro_f1']:.4f} |" for r in selected])
    return rows


def _grid(spec):
    if not spec:
        return [()]
    out = [()]
    for v in spec.values():
        out = [c + (x,) for c in out for x in v]
    return out


def run_cluster(d):
    R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
    res = cluster.choose_k(X, ks=(2, 3, 4, 5, 6, 8))
    best = max(res, key=lambda r: r[1])
    _dump("cluster", {"grid": [{"k": k, "silhouette": round(s, 4), "inertia": round(i, 1)}
                               for k, s, i in res],
                      "best_k": best[0], "best_silhouette": round(best[1], 4)})
    _md("cluster", ["# K-Means 用户分群", "", "| k | silhouette | inertia |", "|---|---|---|"] +
                   [f"| {k} | {round(s, 4)} | {round(i, 1)} |" for k, s, i in res] +
                   ["", f"最优 k = {best[0]} (silhouette={round(best[1], 4)})"])


def _leave_out(R, ratio=0.2, seed=42):
    """按用户留出一部分交互作为测试集, 返回 (R_train, R_test)。"""
    rng = np.random.default_rng(seed)
    Rtr, Rte = np.zeros_like(R), np.zeros_like(R)
    for i in range(R.shape[0]):
        idx = np.where(R[i] > 0)[0]
        if len(idx) < 2:
            Rtr[i, idx] = R[i, idx]
            continue
        rng.shuffle(idx)
        cut = max(1, int(len(idx) * ratio))
        Rte[i, idx[:cut]] = 1.0
        Rtr[i, idx[cut:]] = 1.0
    return Rtr, Rte


def run_recommend(d, epochs=40):
    users, items = d["users"], d["items"]
    R = D.build_matrix(d["inter"], len(users), len(items))
    Rtr, Rte = _leave_out(R)
    W = np.zeros((len(users), len(users)), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], len(users)):
        W[a, b] = W[b, a] = w
    out = {}
    for name, model in [("popularity", RC.Popularity()),
                        ("itemknn", RC.ItemKNN(topk=30)),
                        ("mf", RC.MF(k=16, epochs=epochs, seed=42)),
                        ("socialmf", RC.SocialMF(k=16, epochs=epochs, alpha=0.6, seed=42))]:
        t0 = time.time()
        model.fit(Rtr) if name != "socialmf" else model.fit(Rtr, W)
        S = model.score(Rtr)
        p10 = RC.precision_at_k(Rtr, Rte, S, 10)
        r10 = RC.recall_at_k(Rtr, Rte, S, 10)
        cp, nc = RC.cold_start_users(Rtr, Rte, S, 10)
        out[name] = {"p@10": round(p10, 4), "r@10": round(r10, 4),
                     "cold_p@10": round(cp, 4), "cold_users": nc,
                     "sec": round(time.time() - t0, 1)}
    _dump("recommend", out)
    _md("recommend", ["# 推荐算法对比(按用户 8:2 留出)", "",
                      "| 算法 | P@10 | R@10 | 冷启动 P@10 | 冷启动用户数 | 耗时(s) |",
                      "|---|---|---|---|---|---|"] +
                     [f"| {k} | {v['p@10']} | {v['r@10']} | {v['cold_p@10']} | {v['cold_users']} | {v['sec']} |"
                      for k, v in out.items()])


def run_llm(d):
    cli = llm_client.LLMClient()
    texts = d["texts"][:200]
    t0 = time.time()
    preds = [cli.moderate(t["text"]) for t in texts]
    y = np.array([t["label"] for t in texts])
    p = np.array([r["label"] for r in preds])
    mt = metrics(y, p)
    ev_ok = sum(1 for t, r in zip(texts, preds)
                if r["evidence"] and r["evidence"] in t["text"])
    out = {"backend": cli.backend, "model": cli.model, **mt,
           "evidence_in_text": f"{ev_ok}/{len(texts)}",
           "sec": round(time.time() - t0, 1)}
    _dump("llm", out)
    _md("llm", ["# 大模型审核模块基线", "",
                f"- 后端: {cli.backend} / 模型: {cli.model}",
                f"- Accuracy: {mt['accuracy']}, Macro-F1: {mt['macro_f1']}",
                f"- 证据片段可在原文中回溯: {ev_ok}/{len(texts)}",
                f"- 200 条耗时: {out['sec']}s"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--supervised", action="store_true")
    ap.add_argument("--cluster", action="store_true")
    ap.add_argument("--recommend", action="store_true")
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    a = ap.parse_args()
    d = D.load_all("data")
    if a.all or a.supervised:
        run_supervised(d)
    if a.all or a.cluster:
        run_cluster(d)
    if a.all or a.recommend:
        run_recommend(d, a.epochs)
    if a.all or a.llm:
        run_llm(d)
    print("done ->", REPORT_DIR)


if __name__ == "__main__":
    main()
