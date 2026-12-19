# 校园社群大模型推荐与内容审核平台（课程综合项目基线代码）

本代码包是《人工智能》课程综合项目的**起点工程**：可以离线跑通，但故意留了若干与注释不一致的实现，
需要两人一组在两周内完成功能完善、算法超参数实验与大模型模块改造，并据此撰写实验报告。

## 1. 环境

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # 仅 numpy / fastapi / uvicorn
```

大模型后端默认 `mock`（纯离线规则实现），无 GPU、无网络也能跑通全部流程。
接入国内开源大模型时改环境变量即可，代码无需改动：

```bash
# 本地 vLLM 部署 Qwen2.5-7B-Instruct
export LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct

# 本地 Ollama
export LLM_BACKEND=ollama LLM_MODEL=qwen2.5:7b

# 阿里云百炼（Qwen 系列，OpenAI 兼容模式）
export LLM_BACKEND=dashscope LLM_API_KEY=sk-xxx

# DeepSeek（开源权重 + 官方 API）
export LLM_BACKEND=deepseek LLM_API_KEY=sk-xxx

# 智谱 GLM 系列
export LLM_BACKEND=zhipu LLM_API_KEY=sk-xxx
```

## 2. 一键复现

```bash
python scripts/gen_data.py                 # 生成 D1/D2/D3 数据集到 data/
python ml/train.py --all                   # 跑全部基线, 结果写入 reports/
python app/main.py                         # 打开 http://127.0.0.1:8000
```

## 3. 目录

```
ml/data.py          数据加载、矩阵构建、切分
ml/supervised.py    逻辑回归 / KNN / 高斯朴素贝叶斯 / CART 决策树
ml/cluster.py       K-Means 与轮廓系数
ml/recommend.py     Popularity / ItemKNN / MF / SocialMF 与 P@K、R@K、冷启动指标
ml/llm_client.py    国内开源大模型统一调用层（mock / local / ollama / dashscope / deepseek / zhipu）
ml/train.py         基线实验入口
app/main.py         FastAPI 后端（登录 / 发布 / 推荐流 / 审核记录）
app/static/         前端页面
scripts/gen_data.py 数据生成
reports/            基线实验结果（JSON + Markdown）
docs/实验任务书.md   任务书源文件
```

## 4. 注意

- 报告中出现的每个数字，都应能由 `reports/` 下对应脚本与随机种子复现。
- 代码中若干处实现与注释不一致，属于项目任务的一部分，请自行定位并在报告中说明修正依据。
- 本项目数据全部由 `scripts/gen_data.py` 合成，禁止替换为公开数据集冒充自建数据。

## 5. Windows 运行与当前修复

```powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.lock.txt
./.venv/Scripts/python.exe -m unittest discover -s tests -v
./.venv/Scripts/python.exe app/main.py
```

如已安装 Node.js，可额外执行 `node tests/test_frontend.cjs`，
检查发布请求、页面刷新和 HTML 转义；这不是浏览器视觉验收。

- 推荐接口只返回未交互物品，`k` 范围为 1–100；不足 K 条时不重复、不用已读内容补足。
  `u0001` 已读完 60 条原始内容，初始推荐为空是正常现象，可用 `u0100` 演示。
- 发布接口接收 `{"user_id":"u0100","text":"今晚图书馆一起自习","category":"社团活动"}`，
  类别可省略。正文去首尾空白后需 4–2000 字，参数错误返回 422，未知用户返回 404。
- 审核通过的内容独立写入 `runtime/campus.sqlite3`，成功返回 `item_id`；
  被拦截时不入库，`item_id` 为 null。数据库写入失败返回 503，不虚报发布成功。
- 新内容进入线上候选池，协同过滤正分候选优先；零分候选中，新发布内容按新到旧补位。
  新内容理由明确标注“尚无交互记录”，不承诺每次都进入 Top-K，也不伪造模型分数。
- 发布成功后清空推荐缓存。数据库可重启恢复；当前审核日志仅保存在内存，重启会清空。
  不改动 `data/*.csv`、实验交互矩阵或离线基线报告。
- 可用环境变量 `CAMPUS_DB_PATH` 指定数据库路径。测试使用独立临时数据库，
  不污染演示数据。`runtime/` 已排除在 Git 外，需单独备份才能迁移线上帖子。
- 当前为本机、单进程教学演示，用户编号不是身份认证；缓存失效只协调本进程，
  不应作为公网服务或多进程生产部署。真实鉴权、审核失败策略与性能优化仍待后续实现。
- 约 40 次真实提交的阶段安排见 [开发计划](docs/开发计划.md)，包含首次基线提交。
