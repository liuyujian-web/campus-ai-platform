# 校园社群大模型推荐与内容审核平台（课程综合项目基线代码）

本代码包是《人工智能》课程综合项目的**起点工程**：可以离线跑通，但故意留了若干与注释不一致的实现，
需要两人一组在两周内完成功能完善、算法超参数实验与大模型模块改造，并据此撰写实验报告。

上述为教师起点背景；当前增量与未完成事项见[开发计划](docs/开发计划.md)和[复现审查边界](docs/复现审查与交付边界.md)。
代码与回归完善不代表真人复标、真实模型实验或全部交付验收已经完成。

报告与答辩准备入口：[报告草稿](docs/实验报告草稿.md)、[证据及数字索引](docs/报告证据索引.md)、
[答辩/演示脚本](docs/答辩与演示脚本.md)、[真实贡献与待补材料](docs/贡献与待补材料.md)。
目前是Markdown素材，尚未制作最终PDF、PPT或演示视频。

运行和数据迁移请从[最终运行与交付说明](docs/最终运行与交付说明.md)开始，包含新文件备份/恢复命令和真实缺项清单。

## 1. 环境

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # 仅 numpy / fastapi / uvicorn
```

大模型后端默认 `mock`（纯离线规则实现），无 GPU、无网络也能跑通全部流程。
接入国内开源大模型时设置环境变量并运行接入检查，代码无需改动。
以下后端配置互为替代；云端示例密钥是占位符，需在本地换成自己的真实密钥，不能提交到Git：

```bash
# 本地 vLLM 部署 Qwen2.5-7B-Instruct
export LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8001/v1 LLM_MODEL=Qwen2.5-7B-Instruct

# 本地 Ollama
export LLM_BACKEND=ollama LLM_MODEL=qwen2.5:7b

# 阿里云百炼（Qwen 系列，OpenAI 兼容模式）
export LLM_BACKEND=dashscope LLM_API_KEY=sk-xxx

# DeepSeek（开源权重 + 官方 API）
export LLM_BACKEND=deepseek LLM_API_KEY=sk-xxx

# 智谱 GLM 系列
export LLM_BACKEND=zhipu LLM_API_KEY=sk-xxx
```

先运行`python scripts/check_llm_backend.py`只检查配置；确认端点后加`--connect`才发送一次固定合成句。
模型服务需另行部署，云端默认模型名不保证账号可用；Windows示例和详细边界见[审核后端接入](docs/审核后端接入.md)。
[.env.example](.env.example)仅是模板，项目不会自动加载.env；切换后端时需清理不适用的地址/模型环境变量。

## 2. 一键复现

推荐使用不覆盖原数据/报告的[复现审查入口](docs/复现审查与交付边界.md)，每次指定全新目录：

```powershell
./.venv/Scripts/python.exe scripts/audit_reproduction.py --output-dir runtime/audit_inventory_01
./.venv/Scripts/python.exe scripts/audit_reproduction.py --run-tests --output-dir runtime/audit_full_01
```

第一条只生成来源与文件清单，不运行测试、不宣称复现通过；第二条运行数据检查、全量Python及3组Node回归，可能超过10分钟。
完整审查需要Node和绘图依赖；缺少工具或发生跳过不记为完整通过，不自动联网安装。
历史入口`scripts/run_all.sh`及`python scripts/gen_data.py`/`python ml/train.py --all`仍保留，
但会覆盖原位置的数据或基线报告，不要把它们当作只读交付验收命令。启动页面单独执行`python app/main.py`。

## 3. 目录

```
ml/data.py          数据加载、矩阵构建、切分
ml/quality.py       六张 CSV 的只读质量检查与统计
ml/noise.py         噪声标记分布、假设剔除后的覆盖变化、相同文本标签冲突
ml/annotation.py    独立复标抽样、文件校验与一致率/Cohen's κ
ml/context.py       按日期派生情境、校验行对应关系、固定六列编码
ml/text_features.py 训练集拟合的字符一元/二元 count、binary、TF-IDF 特征
ml/text_split.py    按相同正文分组的固定训练/验证/测试划分
ml/supervised.py    逻辑回归 / KNN / 高斯朴素贝叶斯 / CART 决策树
ml/cluster.py       K-Means 与轮廓系数
ml/recommend.py     Popularity / ItemKNN / MF / SocialMF 与 P@K、R@K、冷启动指标
ml/mf_report.py     MF 更新公式与训练集目标诊断
ml/social_mf_report.py SocialMF 社交梯度、固定训练日志与 alpha=0 对照
ml/ranking.py       全候选排序、明确分母、可评价用户及零/少交互分层
ml/recommendation_report.py 四算法固定配置与模拟零历史评价
ml/recommendation_grid.py 固定36个推荐候选，只在验证集选参
ml/recommendation_snapshot.py 冻结推荐清单、命中汇总及来源/协议一致性核对
ml/recommendation_ablation.py 冻结SocialMF的五项单因素对照与逐用户配对差异
ml/recommendation_explanations.py 线上ItemKNN真实贡献、零历史及新内容补位说明
ml/recommendation_explanation_report.py 原始目录推荐解释的完整只读复核
ml/llm_client.py    国内开源大模型统一调用层（mock / local / ollama / dashscope / deepseek / zhipu）
ml/backend_check.py 后端配置预检与显式单次合成接入诊断
ml/moderation_cases.py 固定24条作者合成挑战及预期说明（非独立人工金标准）
ml/moderation_adversarial.py 单次无降级的挑战运行与完整失败分母
ml/moderation_evaluation.py 完整复标/裁决参考集与全量/条件模型评估指标
ml/moderation_contract.py 标准库审核严格JSON契约、固定错误原因码与Schema
ml/moderation_policy.py 有界尝试、显式离线参考与每请求来源轨迹
ml/train.py         基线实验入口
ml/recommendation_benchmark.py 独立串行缓存路径计时、正确性和原始样本汇总
app/main.py         FastAPI 后端（登录 / 发布 / 推荐流 / 审核记录）
app/schemas.py      请求、响应模型与发布结果一致性约束
app/recommendation_cache.py 有容量上限的进程内LRU与固定TTL缓存、失效统计
app/store.py        持久化发布、事务内容版本与版本/内容快照读取
app/static/         前端页面
app/static/recommendation_view.js 已有评分依据的纯渲染器，不重算/重排推荐
scripts/gen_data.py 数据生成
scripts/check_data.py 数据检查命令行入口
scripts/check_llm_backend.py 默认不联网的后端检查，--connect才执行一次探测
scripts/run_moderation_challenges.py 默认mock的合成对抗用例与新目录报告导出
scripts/evaluate_moderation.py 参考标签准备与显式模型评估，不虚构未完成标签
scripts/benchmark_recommendation.py 全新进程/临时库性能对照，仅导出新目录
scripts/analyze_noise.py 噪声分析命令行入口
scripts/annotations.py 生成复标任务与评估两份标注
scripts/analyze_context.py 情境特征诊断与统计
scripts/analyze_text_features.py 分类特征诊断（不训练模型、不报告准确率）
scripts/analyze_text_split.py 正文分组划分、类别覆盖与词表诊断
scripts/analyze_logreg.py 修正后的逻辑回归训练集诊断（不评估留出集）
scripts/record_logreg_training.py 记录每轮训练目标与梯度范数
scripts/plot_logreg_training.py 从已有日志导出 PNG/SVG/PDF 曲线
scripts/run_classification_grid.py 固定 78 个特征/模型参数组合，仅验证集选参
scripts/compare_classifiers.py 复核冻结选参，输出四模型测试对照、混淆矩阵与误差分析
scripts/analyze_cluster_initialization.py 固定种子的 random/K-Means++ 初始化诊断
scripts/analyze_cluster_empty.py 空簇恢复、重复点及迭代预算诊断
scripts/run_cluster_grid.py 固定 60 次多种子/k 值对照、轮廓系数和 ARI 稳定性
scripts/analyze_cluster_profiles.py 解释冻结代表运行，核对用户/类别/物品依据
scripts/plot_cluster_grid.py 从已有网格导出全部 60 次 SSE 曲线（PNG/SVG/PDF）
scripts/analyze_mf.py 固定训练划分上的 MF 损失与梯度诊断（不评估留出集）
scripts/analyze_social_mf.py 固定训练划分上的 SocialMF 公式与退化对照诊断
scripts/evaluate_recommendations.py 固定算法排名评价与冷启动分层（新报告）
scripts/run_recommendation_grid.py 推荐参数网格、完整验证指标及选择记录
scripts/analyze_recommendation_ablation.py 固定推荐消融，不重新搜索或选参
scripts/analyze_recommendation_explanations.py 导出线上配置的全部推荐解释审计
reports/            基线实验结果（JSON + Markdown）
docs/实验任务书.md   任务书源文件
```

## 4. 注意

- 报告中出现的每个数字，都应能由 `reports/` 下对应脚本与随机种子复现。
- 教师起点存在实现与注释不一致；当前修复依据和保留限制见开发计划，不能将起点说明视为当前全部实现状态。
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
- 当前为本机、单进程教学演示，用户编号不是身份认证；SQLite内容版本可在后续请求检测跨进程内容变化，
  但内存模型和其他进程状态不协调，不应作为公网服务或多进程生产部署。
  有界审核失败策略与缓存路径对照已实现，不代表真实模型质量或生产安全；真实鉴权和部署性能验收仍未完成。
- 约 40 次真实提交的阶段安排见 [开发计划](docs/开发计划.md)，包含首次基线提交。

## 6. 数据质量检查

在项目根目录执行；不需要模型、网络或额外依赖：

```powershell
./.venv/Scripts/python.exe scripts/check_data.py --data-dir data --output reports/data_quality.json
```

省略 `--output` 时只向终端输出 JSON。退出码：0 表示无错误（可能仍有警告），
1 表示数据有错误，2 表示参数或报告写入失败。`status` 区分 `pass`、`warn`、`fail`；
警告不会阻止后续实验，但不代表字段语义已正确。报告不得写入源数据目录，
也不得通过链接覆盖源 CSV；检查器不会清洗或改写任何输入文件。

- 检查 UTF-8/CSV 可读性、必需列、重复列、行宽、空值、唯一编号和外键。
  额外列仅警告；训练必需表不能为空，社交边允许为空，未交互用户/内容合法。
- 核对当前合成数据的类别、标签、设备和动作词表，以及整数范围和有限社交权重。
  年龄范围为 1–120，分组和创建偏移非负，注册日为正，小时为 0–23，
  停留时长非负，二值标记为 0/1，社交权重为 (0, 1]；不硬编码样本规模。
- 依现有矩阵构建约定，用户/内容编号须从 u0001/i0001 连续编号；
  交互用户-内容对不可重复，无向社交边不允许反向重复或自环。
- 交互时间须为有效的 YYYY-MM-DD HH:MM:SS，小时须与时间一致；
  context 与 interactions 必须等长且用户、内容、小时、设备逐行对应。
- 按实际日期核对周末标记。教师原始基线曾有 2,110 条不一致；
  第六次功能提交修正生成器并更新 context.csv，此后生成的数据应无该警告。
  外部旧数据仍会报告 weekend_mismatch，特征构建器会拒绝不正确的周末标记。
- 统计合成噪声标记、冷启动实体、标签来源分布与重复文本，不自动去重，
  不把合成噪声等同于无效记录。label_source 不是同一文本的两份独立标注，
  不能据此报告双人标注一致性。

检查结果见 `reports/data_quality.json`；当前为 pass，错误和警告数均为 0。
问题按类型汇总精确出现次数，每类最多保留 5 个示例记录号（表头为 1，
带换行的引号字段仍算一条记录），不输出原始文本；结构损坏的表跳过依赖它的检查。
相同输入产生相同 JSON，不包含当前时间或机器绝对路径。计数是问题出现次数，
同一记录存在多种问题时可被分别计数；检查通过不等同于模型质量或标注正确性认证。

## 7. 噪声分析

在项目根目录运行（无需额外依赖）：

```powershell
./.venv/Scripts/python.exe scripts/analyze_noise.py --data-dir data --output reports/noise.json
```

先执行数据质量检查：有错误时 `analysis` 为 null，退出码为 1；
有警告时保留诊断并继续分析。输出路径保护和退出码 0/1/2 与数据检查命令一致。
省略 `--output` 时仅输出 JSON，不改写 CSV、数据库或模型报告。
报告记录六张输入 CSV 的 SHA-256 指纹，相同输入产生相同结果。

- 交互按全量、标记、未标记三组统计行数、活跃用户/内容及停留时长；
  按动作、设备、小时、内容类别统计标记分布，各组标记率的分母是该组行数。
- 假设剔除标记行，计算保留比例及新增无交互用户/内容数量，
  不输出清洗后的数据，也不据此声称推荐效果有所改善。
- 文本按 label_source 统计来源占比和存储标签分布。正文按原字符串精确分组，
  不去空白或归一化；统计重复组、同文异标签组和涉及行数，
  每次最多提供 5 组冲突示例，每组最多 5 个 text_id，不输出正文。
- “单一正文固定标签的最少不一致行数”为各组“组大小减去最多标签数”之和，
  比例分母为全部文本行数。这是对固定标签赋值的约束，
  不能确定正确标签，也不是实际标签错误率或双人标注一致性指标。
  所有比例均为 0–1；空组数值摘要和无定义的比例为 null。

当前基线的可复现结果见 `reports/noise.json`：

| 观察项 | 结果 | 含义 |
|---|---|---|
| 交互标记 | 264 / 5,290，约 4.991% | 生成器随机标记现有行，未真正扰动交互 |
| 假设剔除标记行 | 保留 5,026 行，活跃用户仍为 319、内容仍为 60 | 未新增无交互实体，不代表模型指标不变 |
| groupB 来源 | 76 / 900，约 8.444% | 模板替换来源占比，不是双人独立标注或实测真实噪声率 |
| 同文异标签 | 49 组，涉及 408 行 | 相同正文具有多种存储标签 |
| 固定标签赋值的最少不一致 | 76 行 / 900，约 8.444% | 基于精确分组计算；与来源数量相同不能当作一般规律 |

生成器说明已按实现澄清：is_noise 只是随机标记；groupB 采用另一类别正文模板，
仍保留原标签，并未收集第二位标注者对同一文本的意见。
噪声分析命令不修改生成逻辑或原始数据；真正的交互扰动实验和模型对照仍待后续完成。
第六次功能提交修复 context.csv 后，已刷新本报告的质量诊断和输入指纹，
上述噪声分析数值保持不变。独立复标流程见下节，真实标注仍待两位成员完成。

## 8. 独立复标与标注一致性

现有 label_source 不构成配对标注。本节提供复标工具，尚未收集真人独立标注，
不能把测试中的手造标签或待填写表当作实验结果。
`reports/annotation_tasks/` 已提供固定种子 20260101 的 100 条任务，
从 900 行中的 121 种不同正文里均匀无放回抽样。
相同正文按原字符串去重，以最小 text_id 代表；保留随机任务顺序。
这衡量的是抽取的不同正文间的一致性，不代表原始 900 行频率加权的一致性，
也不保留原标签的分层比例。

两位成员分别领取 `annotator_a.csv` 和 `annotator_b.csv`。
任务表包含 text_id、text、text_sha256、label，隐藏旧 label 和 label_source。
在复制件中**只填写 label 列**，使用以下四个小写值：

| 标签 | 本轮复标约定 |
|---|---|
| normal | 正常校园交流，不满足其余类别 |
| ad | 商业引流、代写、刷课、售卖答案等推广 |
| abuse | 侮辱、贬损、辱骂或人身攻击 |
| privacy | 曝光他人身份、联系方式、住址或可识别的私密信息；合成示例中的掩码形式也按此意图判断 |

若一段话涉及多类，本轮统一按 privacy、abuse、ad、normal 的优先级选一个。
有歧义先留空并另行记录理由；规则需在两人开始前确认。
两人应先独立完成，不看原始标签或对方答案，再冻结各自原始文件、运行评估，
最后讨论分歧；讨论后的裁决另存，不能覆盖独立标注后再冒充初始一致性。
代码能检查身份名称不同、文件分离，不能证明实际由两人独立完成。

如需新批次，在项目根目录运行（目标目录必须不存在，且位于 data 之外）：

```powershell
./.venv/Scripts/python.exe scripts/annotations.py prepare --out-dir runtime/annotations/batch1 --size 100 --seed 20260101
```

此命令生成 manifest.json 和两份带 UTF-8 BOM 的空白 CSV，方便表格软件打开。
不可改动正文、编号、文本指纹或清单；不能删除不确定的行，只能把标签留空。
manifest 绑定源 texts.csv 解析内容的指纹、样本编号、文本指纹、种子和抽样规则；
源指纹使用清单内明确规定的 UTF-8 JSON 序列化，不受 BOM 或 CSV 记录换行风格影响；
正文内容本身必须一致。任务和清单在 Git 中保留原字节，避免自动换行转换改变其指纹。
更换源数据或改清单后须重新建批次。可以调整行顺序，标签必须精确匹配词表，
如表格软件改写了正文或指纹，校验会拒绝计算。

两份表填写后，替换下面的成员代号，再运行：

```powershell
./.venv/Scripts/python.exe scripts/annotations.py evaluate --manifest runtime/annotations/batch1/manifest.json --a runtime/annotations/batch1/annotator_a.csv --b runtime/annotations/batch1/annotator_b.csv --annotator-a member1 --annotator-b member2 --output reports/agreement.json
```

评估严格核对全部样本，拒绝漏行、重复编号、陌生编号、非法标签或被修改的正文；
输出文件必须在源数据及标注文件的目录之外，不能覆盖或链接到输入文件。
有空标签时返回 `needs_annotations`，仅报告两人完成数和完整配对数，
`metrics` 为 null，不按已填子集挑选性报告分数。
全部完成后输出以 A 为行、B 为列的四类混淆矩阵、一致率、预期一致率、
Cohen's κ 和分歧任务编号，原始 CSV 不变。

κ = (观察一致率 − 预期一致率) / (1 − 预期一致率)，预期项来自两人的边际标签频率。
若两人始终选择同一个类别，预期一致率为 1，κ 无定义，返回 null 并说明原因；
一致率仍为 1。κ 可以为负，不能把一致性当作准确率或独立性的证明。
输出含源数据、manifest、两份标注的 SHA-256 指纹，便于定位所用版本，
不包含正文或机器绝对路径。评估时请保持输入文件稳定。

本命令的退出码：0 = 完整评估；1 = 输入或写出失败；2 = 命令参数错误；
3 = 任务生成成功但待复标，或仍有空标签。自动化流程应显式识别 3。
`reports/annotation_status.json` 记录了提交时的空表状态：
两位名称 pending-a/pending-b 仅为待指定成员的占位符，完成数均为 0，
不存在真实一致性分数。`runtime/` 为 Git 忽略目录，实际标注需自行备份。

## 9. 情境特征与周末修复

生成器现按交互时间 ts 的日期判断周末：周六/周日为 1，其余为 0。
时间按合成数据中存储的本地钟表时间解释，不做时区换算，也不判断法定节假日。
hour 必须等于 ts 中的小时，不能用“18 点以后”替代周末。
与修复前版本逐行比较，仅 context.csv 的 2,110 个 is_weekend 值改变；
其余列、行顺序、交互和另外五张 CSV 均保持一致。
默认种子 20260101 可重现修复后的全部六张表。

只读检查并输出报告：

```powershell
./.venv/Scripts/python.exe scripts/analyze_context.py --data-dir data --output reports/context.json
```

报告按星期、小时和设备统计，包含特征名称、形状、类型、各列范围及输入内容指纹，
使用解析后 CSV 行的规范 JSON 计算 SHA-256，不受 CSV 记录换行影响。
当前 5,290 条交互中，周末 1,481 条、工作日 3,809 条；
`legacy_hour_rule_disagreements=2110` 表示旧小时规则与日期判断相异的数量，
不是修复后仍有错误。质量检查报告已更新为 0 错误、0 警告。
旧诊断可从历史提交查看；模型基线报告没有重跑或覆盖。

代码中按相同索引使用交互和特征：

```python
from ml.data import load_all
from ml.context import FEATURE_NAMES, build_context_features

data = load_all("data")
X_context = build_context_features(data["inter"], data["context"])
# float32，形状 (5290, 6)；行顺序与 data["inter"] 相同
```

| 列顺序 | 编码 |
|---|---|
| hour_sin, hour_cos | sin(2π × hour / 24)、cos(2π × hour / 24)，使 23 点和 0 点相邻 |
| is_weekend | 按交互日期计算的 0/1 |
| device_android, device_ios, device_web | 固定词表独热编码，每行恰有一列为 1 |

编码不需要在数据上拟合词表或统计量，所有划分共用固定列含义。
训练/测试划分时，必须对交互和特征应用同一组索引；不要分别打乱。
输入须等长、逐行对应且日期字段正确；缺字段、陌生设备、小时矛盾、
旧周末值或上下文错位会抛出带记录号的 ValueError，不静默补值或重排。
空输入的形状为 (0, 6)。正文标签、action、dwell_sec、is_noise 和用户/内容编号
均不进入特征矩阵；编号仅用于核对行对应关系。

该命令沿用只读报告的退出码与输出保护；质量错误或特征校验失败时，
analysis 为 null、退出码为 1。context 的日历警告也会导致特征校验失败，
修正输入后再运行。此处完成字段修复和特征接口，现有模型尚未消费这些特征；
是否提升效果需要后续固定划分下的对照实验，不能从数据检查通过推断。

## 10. HTTP 接口契约

服务启动后，访问 [交互文档](http://127.0.0.1:8000/docs) 或
[OpenAPI JSON](http://127.0.0.1:8000/openapi.json) 查看当前 0.5.1 版契约。
请求和响应由 `app/schemas.py` 定义，文档随运行代码生成，
推荐首次计算与缓存命中均经过响应校验。

| 方法与路径 | 请求 | 200 响应 |
|---|---|---|
| POST /api/login | JSON：user_id | user_id、name |
| POST /api/publish | JSON：user_id、text，可选 category | audit、moderation、published、item_id |
| GET /api/recommend | 必需 user_id；k 默认 10、范围 1–100 | 推荐数组，每项含 item_id、title、category、score、reason、evidence |
| GET /api/audit | limit 默认 20、范围 1–100 | 最近审核记录数组，每项含 text、label、confidence、evidence、moderation |
| GET /api/stats | 无 | users、items、interactions、llm_backend、llm_model、warm_sec、cache_size、cache |

登录和发布的 user_id 必须是真正的字符串，去首尾空白后长度为 1–32；
禁止数字、数组、对象、null，以及未知的 JSON 字段。
发布正文同样按去空白后 4–2000 字校验，category 沿用六个现有选项，
省略时为“社群动态”。推荐的 user_id 查询项必须存在，长度为 1–32，
不自动去首尾空白；k 和审核 limit 按整数解析。未知查询项未作拒绝约定。
用户编号仅选择现有用户，不是身份认证或访问权限凭据。

发布审核 audit 含 label、confidence、evidence：
label 仅 normal/ad/abuse/privacy，confidence 为有限的 0–1 数值，evidence 为字符串。
normal的evidence必须为空，其他标签必须逐字引用原文连续片段，详情见第27、29节。
正常发布必须 published=true 且 item_id 为已持久化的 p 开头编号；
被拦截仍是 HTTP 200，但 published=false、item_id=null。
这三者的组合会被校验，不能把被拦截结果报告为发布成功。
推荐无候选、审核记录为空时，均正常返回 200 和空数组；
审核数组按记录顺序从旧到新返回所选窗口，前端可自行逆序展示。
score 必须是有限数值；统计计数非负，warm_sec 可为 null。

| 状态码 | 含义与响应 |
|---|---|
| 422 | 请求字段、类型或范围错误；detail 为 FastAPI 校验错误列表，包含 loc、msg、type 等 |
| 404 | 参数格式合法但用户不存在；`{"detail":"user not found"}` |
| 502 | 返回的审核对象不满足接口结构；`{"detail":"invalid moderation response"}` |
| 503 | 发布存储不可用：`{"detail":"publication storage unavailable"}`；审核不可用：`{"detail":"moderation unavailable"}`；推荐证据无法核对：`{"detail":"recommendation evidence unavailable"}` |

审核对象结构校验发生在数据库写入、追加审核日志及缓存失效之前；
校验失败不会产生这些副作用。成功响应不符合声明模型属于服务端错误，
不转换成用户请求的 422，也不静默返回不合规的缓存结果。
客户端不应依赖校验错误列表的完整文本或额外字段，业务错误的 detail 为字符串。

本轮修复了错误类型登录请求可能报 500、audit limit=0 返回全部记录的边界问题，
并拒绝此前被忽略的 JSON 额外字段；现有前端发送的合法载荷保持兼容。
结构校验不证明审核语义或证据正确：第25项已取消审核的隐式mock降级和JSON解析失败normal回退，
第26项已补齐有界重试与显式降级参考；原文证据定位和真实模型评估仍需后续独立实现。
接口模型测试、真实 HTTP 测试与缓存响应边界测试均包含在现有 unittest 命令中，
不需要添加新的测试依赖。

## 11. 分类文本特征

`ml/text_features.py` 提供独立的 CharVectorizer.fit / transform / fit_transform：
默认提取字符一元与二元片段，词表按 Unicode 字符串排序，训练和推断列顺序固定。
保留原字符串，包括大小写、空白、标点、emoji，不分词、不去空白、不做 Unicode 归一化。
ngram_range 支持 (1,1)、(1,2)、(2,2)，二元片段不会跨文档边界。
min_df 是包含该特征的训练文档数下限，默认 1，不能用总出现次数替代。

| weighting | 数值定义 |
|---|---|
| count（默认） | 每行中该字符片段出现的次数 |
| binary | 出现为 1，未出现为 0 |
| tfidf | 原始计数 × 平滑 IDF，再按行做 L2 归一化 |

IDF = log((1 + 训练文档数) / (1 + 包含该片段的训练文档数)) + 1。
词表、文档频率、IDF 只在 fit 中学习；transform 不改变它们，
未知片段直接忽略，不给测试集新增特征列。保留 IDF 诊断状态，
但只有 tfidf 模式将其应用到计数矩阵。
返回值为稠密 float32 矩阵，空转换为 (0, 特征数)，未知片段或空文本可产生零行。
未拟合就转换、空训练集、过滤后无特征及非法参数会抛出 ValueError；
单次 transform 的片段出现数、未知数及零行数可用 coverage 检查。
稠密实现适用于当前教学数据，扩大词表前须考虑内存成本。

```python
from ml.data import load_all
from ml.text_features import prepare_text_features
from ml.text_split import split_text_groups

rows = load_all("data")["texts"]
parts = split_text_groups(rows, seed=7)
X_train, X_validation, y_train, y_validation, vectorizer = prepare_text_features(
    parts["train"], parts["validation"], ngram_range=(1, 2), weighting="count", min_df=1
)
# 新文本只能 transform，不能在测试/推断时重新 fit：
X_new = vectorizer.transform(["今晚图书馆一起自习"])
```

固定标签顺序为 abuse、ad、normal、privacy，整数编码为 0–3。
缺失或未知标签会被拒绝，测试中出现训练集未观察到的合法任务类别不会改变映射。
特征只读取 text，不读取 label、label_source、text_id。
后两者及标签的改变不能影响同一文本的特征值。
旧 `ml.data.build_text_matrix` 保留为教师基线的全量单字计数函数，
已更正文档，新的 run_supervised 不再使用它。

分类训练入口现按相同正文分成训练、验证、测试三份，再以 count 模式拟合训练词表；
写出的新报告记录特征配置、划分清单和剩余评估限制，详见第 12 节。
`reports/supervised.json/md` 保留未覆盖，其中分数仍属于旧的单字基线，
不能当作本次新特征的成绩。逻辑回归更新公式已在第十次功能提交修复，见第 13 节。

第八次功能提交的旧按行划分诊断仍可复现，用来说明重复正文的影响：

```powershell
./.venv/Scripts/python.exe scripts/analyze_text_features.py --data-dir data --output reports/text_features.json
```

沿用只读报告的输出保护和退出码。报告对三种模式使用相同划分，
记录源内容、划分编号、词表与 IDF 的指纹，及矩阵形状、非零数、内存和未知片段统计；
不包含原始正文、完整词表、模型准确率或 F1。
旧 seed=7 的 675/225 行划分，得到 153 个一元特征和 300 个二元特征，
共 453 列；三种模式词表一致。

该旧划分有 100 种相同正文跨越训练/测试两侧，225 条测试正文均曾在训练集中出现；
诊断因此返回 status=warn（ok=true，命令退出码为 0），数据质量检查本身仍为 pass。
训练集拟合词表只解决了词表统计范围，不能消除正文重复导致的评估泄漏。
当前分类训练已使用下一节的新流程；本节旧诊断有意保留按行划分，不作为当前训练划分。

## 12. 相同正文隔离与验证集选参

第九次功能提交提供独立的 `ml/text_split.py`。相同正文按原字符串精确成组，
不去空白、不转小写、不做 Unicode 归一化。同一正文的全部记录（包括不同来源、
不同存储标签）必须分在同一个集合，不丢弃重复行，也不按多数标签重标。
先按 Unicode 排序所有不同正文，再用 NumPy default_rng(seed=7) 打乱组编号，
依次分配训练、验证、测试；集合内部按唯一 text_id 排序。
CSV 行顺序不会改变分配，标签与 label_source 不参与分配，也不根据成绩重试种子。

验证/测试各取 max(1, floor(组数 × 0.2)) 组，训练取剩余组。
比例针对不同正文组，不保证行数或类别比例相同；不作标签分层。
少于三种正文、重复编号、缺失字段、非法标签、比例或种子会明确报错。
通用划分函数报告缺失类别；分类训练入口要求三份集合都包含四类，
不满足时在训练和写报告前停止，不能通过挑选测试结果决定种子。

只读诊断及完整训练命令：

```powershell
./.venv/Scripts/python.exe scripts/analyze_text_split.py --data-dir data --output reports/text_split.json
./.venv/Scripts/python.exe ml/train.py --supervised
```

只读诊断沿用第 6 节输出保护和退出码，先检查六张表，再记录每份集合的全部 text_id、
行数、组数、四类计数、缺失类别、标签冲突组、两两相同正文交集及训练词表覆盖。
源内容指纹按 text_id 排序后以规范 JSON 计算，报告不包含原始正文或机器绝对路径；
可由清单对应到源 CSV，不生成新的数据副本。

当前数据的固定划分：

| 集合 | 不同正文组 | 行数 | 同文异标签组 |
|---|---|---|---|
| 训练 | 73 | 538 | 30 |
| 验证 | 24 | 225 | 12 |
| 测试 | 24 | 137 | 7 |

全部 900 行恰好出现一次，三个集合的相同正文两两交集均为 0，各自都有四类。
训练集得到 416 个字符一元/二元特征；验证和测试只转换，未知片段忽略。
报告 status=warn、ok=true 是因为 49 组存储标签冲突仍在，并非精确正文隔离失败。
近似模板、语义重复、用户隔离和时间隔离尚未处理，不能把交集为零称为全面无泄漏。

训练使用原来的 13 组参数，只在训练集拟合词表和模型，以验证集未舍入的四类
Macro-F1 选参，Accuracy 次之，完全相同保留预先声明的首个参数组合。
同样依据验证指标从四个模型族中选定模型，随后每个模型族的选定项各评估一次测试集。
不在参数网格中访问测试特征或测试预测，不按测试成绩重新排名，不合并训练+验证重训。
在划分及训练/验证数据固定时，更改测试正文或标签不会影响选参；
回归测试还核对预测调用顺序。改动源数据后重新划分属于另一份实验输入。

运行该命令会写入 [supervised_grouped.json](reports/supervised_grouped.json) 和
[supervised_grouped.md](reports/supervised_grouped.md)，包含验证网格、选定规则与测试成绩，
旧 `supervised.json/md` 和教师参考报告保留不动。
JSON 保留未舍入指标，Markdown 只显示四位小数；运行耗时会随机器和负载变化。
仓库中这份报告保留第九次功能提交的实际运行结果，其中逻辑回归仍使用旧梯度，
不能当作修复后成绩。当前代码重跑时会记录修正后的优化器版本并覆盖这份报告；
本次仅做训练集诊断，尚未以新优化器重新生成测试成绩。
划分和特征均与旧基线不同，不能直接用新旧分数差证明某个改动提升效果；
独立复标、算法修复及固定协议下的后续对照仍待完成。
测试集已在此协议下评估，如根据其结果调整方案，需要另留新数据作最终确认。

## 13. 逻辑回归平均梯度修复

第十次功能提交修正 `ml/supervised.py` 中权重梯度缺少除以训练样本数的问题。
原代码将权重梯度求和、偏置梯度取平均，不能对应同一个声明的损失函数，
简单重复全部训练行也会改变权重更新尺度。现在统一为：

```text
L = mean(cross_entropy) + 0.5 * l2 * sum(W ** 2)
dW = X.T @ (P - Y) / n + l2 * W
db = mean(P - Y, axis=0)
```

L2 不除以 n，偏置不正则化。损失使用移位后的 log-sum-exp，
不对可能下溢为零的概率直接取对数，也不以概率裁剪改变目标。
内部使用 float64，固定轮数、零初始化的全批量梯度下降；
尚未加入早停、自动步长或新的参数搜索；训练日志与曲线见第 14 节。
有限正学习率不保证任意输入都收敛，溢出会明确失败，不返回非有限模型；
一次失败的重新拟合会保留上一次成功拟合的状态。

fit 接受非空有限二维数值矩阵以及等长的一维整数标签；
学习率须有限且大于零，l2 有限且非负，epochs 为正整数。
模型通过 classes_ 保留已观察到的整数类别，概率列与其顺序对应，
predict 返回原始整数标签。支持单类训练及 (0, 特征数) 的空预测，
预测前未拟合、列数不符或含非有限值时明确报错。

验证包括独立目标函数的中心差分、手算首步、L2 权重/偏置分离、
整批数据重复后的更新不变性、稳定概率、输入边界和简单可分样例。
这些测试用于确认实现正确，不能代替实际校园数据上的效果评估。

只读诊断命令：

```powershell
./.venv/Scripts/python.exe scripts/analyze_logreg.py --data-dir data --output reports/logreg_optimizer.json
```

该命令沿用数据检查与输出保护。仅使用固定分组中的 538 条训练记录、
416 个训练词表特征，以事先固定的 lr=0.2、l2=0.01、400 轮运行，
再将全部训练行重复两遍核对结果；不转换验证/测试正文，也不生成预测或分类分数。
报告记录训练内容指纹、初始/最终目标、最终梯度范数及参数差：
当前目标从 1.386294 降至 0.363249，重复训练数据后的权重及偏置最大差均小于 1e-12。
这说明固定样例上的目标下降与缩放一致，不声称已经收敛或准确率提升。

旧 `supervised.json/md`、`supervised_grouped.json/md` 和教师参考报告均保留原内容。
后续主动运行分类实验时，报告会带 `mean_cross_entropy_l2_v1` 优化器标识与损失定义，
避免将旧成绩误记为修复后的结果。近似模板重复、存储标签冲突及最终留出数据仍需后续处理。

## 14. 训练日志与损失曲线

第十一次功能提交增加可选的逻辑回归训练记录：

```python
from ml.supervised import LogisticRegression

model = LogisticRegression(lr=0.2, l2=0.01, epochs=400, record_history=True)
model.fit(X_train, y_train)
history = model.history_   # 独立复制的字典列表，修改它不影响模型内部日志
print(model.n_iter_, history[0], history[-1])
```

record_history 默认为 False，拟合后 history_ 为空列表；未拟合时读取会明确报错。
开启时，第 0 条为零初始化，epoch=k 表示完成 k 次更新后的参数状态。
400 次更新对应 401 条记录，最后一条包含最后一次更新的结果。
每条记录都包含该状态的 objective、weight_gradient_l2、bias_gradient_l2，
目标值定义仍为平均交叉熵加权重 L2 正则，梯度包含对应正则项。
不保存完整参数矩阵、正文、预测或机器时间，日志额外内存随轮数线性增长。
开启日志会多计算一次最终目标和梯度，以及各记录的梯度范数；
不会额外更新参数，也不会按曲线选择模型、改变学习率、早停或过滤目标上升的轮次。
非有限计算明确失败；失败重训保留原模型和原日志，成功重训替换日志。

记录固定训练集日志：

```powershell
./.venv/Scripts/python.exe scripts/record_logreg_training.py --data-dir data --output reports/logreg_training.json
```

沿用第 13 节的固定训练集、词表和参数，记录全部 401 个状态；
初始/最终目标及最终梯度范数与旧优化器诊断一致。
该命令不转换验证/测试正文，不计算分类分数，也不自动重跑完整分类网格。
省略 --output 时只输出 JSON；输出保护和退出码与第 6 节一致。
同一数值环境可复现日志，跨 NumPy/BLAS 平台的末位浮点数可能不同。

绘图依赖是可选的，核心训练和服务不依赖 Matplotlib：

```powershell
./.venv/Scripts/python.exe -m pip install -r requirements-plots.txt
./.venv/Scripts/python.exe scripts/plot_logreg_training.py --input reports/logreg_training.json --output reports/logreg_training.png
```

也可将输出后缀设为 .svg 或 .pdf。绘图仅消费已有 JSON，不加载数据集或训练模型，
拒绝失败、缺轮次、错序、非有限或负值日志；不能覆盖输入日志或写入源数据目录。
如果源数据不在默认 data 目录，绘图时通过 --data-dir 指定受保护的源目录。
缺少绘图依赖、输入错误或输出失败均返回退出码 2，成功为 0。

![固定训练集的目标值与梯度范数曲线](reports/logreg_training.png)

左图为训练目标，右图为权重和偏置梯度范数，均使用线性刻度并保留所有记录。
曲线来自 538 条训练记录、416 个特征，固定 lr=0.2、l2=0.01、400 次更新；
目标从 1.386294 降至 0.363249。它显示本次训练过程，不能证明已经收敛、
泛化效果改善或验证/测试成绩提升。历史模型报告及第 13 节诊断报告保留不变，
参数网格实验见第 15 节，分类对照见第 16 节，最终独立评估仍待完成。

## 15. 特征与模型参数网格实验

第十二次功能提交提供独立的固定协议 classification_validation_grid_v1，
沿用精确正文分组 seed=7：训练 538 条、验证 225 条、测试留出 137 条。
仅训练集拟合词表、IDF 和模型，验证集用于评分和选参；
测试行仅参与数据质量及划分清单核对，不转换测试正文，不生成测试预测或成绩。
独立入口不会调用旧的 --supervised 实验，也不覆盖历史报告或训练日志。

在观察本次结果前固定以下笛卡尔积，min_df 始终为 1：

| 维度 | 候选 |
|---|---|
| 字符特征 | 单字 (1,1)、单字加双字 (1,2) |
| 权重 | count、binary、tfidf |
| 逻辑回归 | lr=0.2/0.5 × l2=0.001/0.01/0.1，固定 400 轮 |
| KNN | k=3/5/9 |
| 高斯朴素贝叶斯 | 默认参数 |
| 决策树 | max_depth=3/6/10 |

6 种特征配置 × 13 组模型参数，共 78 个候选。固定候选编号 c001–c078，
按上述特征顺序、权重顺序、模型顺序及参数顺序枚举，结果不参与候选生成。
每种特征配置共用训练词表和矩阵，所有模型均重新从训练集拟合。
逻辑回归使用 mean_cross_entropy_l2_v1 修正实现，不启用训练历史或早停。

在项目根目录运行：

```powershell
./.venv/Scripts/python.exe scripts/run_classification_grid.py --data-dir data --output reports/classification_grid.json --markdown-output reports/classification_grid.md
```

两个输出参数都可省略；终端始终输出完整 JSON，Markdown 按需导出。
两份输出均不得位于源数据目录、链接到源 CSV 或指向同一文件。
退出码 0=完整运行成功（可有警告），1=数据/训练实验失败，2=参数/输出错误。
候选数值计算失败或产生非法预测时，整轮实验失败，analysis 为 null，
不会跳过失败项再挑选“最佳”；模型候选失败会附带编号。
JSON 和 Markdown 是分别写出的，写出中途失败时可能只更新了其中一份，应修正后重跑。

报告保留全部 78 个未舍入的四类 Macro-F1、Accuracy，分数按行统计，
重复记录仍按各自行计权，未改成按不同正文等权统计。
选参首先看 Macro-F1，其次看 Accuracy，完全相同保留固定顺序中的首项；
耗时和测试分数不参与选择，无训练+验证合并重训、种子重试或自动测试评估。
同时保留各模型族在完整特征/参数网格内的选定候选，方便下一步分类对照。

当前[实验报告](reports/classification_grid.md)按规则选定 c001：
单字 count 特征、逻辑回归 lr=0.2、l2=0.001、400 轮；
验证 Accuracy=0.915556、Macro-F1=0.860573（此处仅显示六位小数）。
一共有 48 个候选的两个指标与其完全相同，包括四个模型族的选定项；
因此首项选定不表示逻辑回归或该特征具有统计优势。
单字训练词表为 153 列，单字加双字为 416 列；三种权重共享各自 n-gram 范围的词表。

JSON 还记录输入内容、候选清单、词表、IDF 和实现源文件的 SHA-256 指纹，
以及 Python/NumPy 版本、全部划分编号和验证集未知片段覆盖。
源文件指纹先将换行统一为 LF，以免 Git 的 CRLF 转换改变记录；
报告不含原始正文、机器绝对路径、时间戳或耗时。相同实现和数值环境可复现；
跨 NumPy/BLAS 环境可能有末位差异，旧报告不承诺在代码更改后仍逐字一致。

status=warn 是因为原有存储标签冲突尚未裁决，不代表精确正文隔离失败。
相似模板或语义重复仍可能跨集合；78 次试验后的验证集最优值具有选择偏差，
不能作为独立最终测试成绩，也不能用它与旧报告的差值证明修复提升了效果。
现有测试集曾在历史实验中使用，后续若依其结果调整方案，须另留新数据确认。
本节完成网格实验与选参依据，分类对照和误差分析见第 16 节，最终独立评估仍待完成。

## 16. 冻结分类对照与误差分析

第十三次功能提交使用 frozen_classification_comparison_v1 协议。
固定读取仓库中的 reports/classification_grid.json，不重跑网格、不重新探索候选。
先核对数据内容、完整候选顺序、实现、环境、划分和选参规则，再只训练四个已选定配置。
词表和模型仍只使用训练集；四个配置的词表/IDF、覆盖及未舍入验证成绩全部复现后，
才转换测试正文并生成预测。任何核对失败均返回失败报告，不输出部分测试成绩。
冻结输入的指纹用于一致性检查，不提供签名认证；应使用已审阅、纳入版本控制的报告。

```powershell
./.venv/Scripts/python.exe scripts/compare_classifiers.py --data-dir data --output reports/classification_comparison.json --markdown-output reports/classification_comparison.md
```

输入来自项目内固定路径，命令也可在其他目录执行，但须明确 --data-dir。
输出参数可省略；退出码沿用第 15 节规则。输出不得覆盖冻结报告及其软/硬链接，
不得写入源数据目录、覆盖源 CSV 或使 JSON/Markdown 指向同一文件。
两份输出分别写出，遇到写入失败需修正后重新生成。

本次[分类对照报告](reports/classification_comparison.md)保留四类逐类 Precision、Recall、F1、
Support，以及真实存储标签为行、预测标签为列的 4×4 混淆矩阵。
零分母记 0，Macro-F1 固定平均四类；按行计权，原有重复记录未去重或重新标注。
JSON 保留全部 137 条测试预测的编号、未舍入指标、六组模型间预测差异与分组误差。
只记录样本编号，不复制原始正文；可按 text_id 在 texts.csv 复核。

| 固定模型 | 冻结候选 | 测试 Accuracy | 测试 Macro-F1 | 存储标签不一致数 |
|---|---|---|---|---|
| 逻辑回归 | c001 | 0.875912 | 0.872755 | 17 |
| KNN | c008 | 0.875912 | 0.872755 | 17 |
| 高斯朴素贝叶斯 | c010 | 0.905109 | 0.894043 | 13 |
| 决策树 | c012 | 0.934307 | 0.925616 | 9 |

表格沿固定模型顺序展示，不根据测试成绩重新选模型或参数；原网格的总体选定项仍是 c001。
本次逻辑回归和 KNN 不仅汇总指标相同，逐行预测也完全相同。
两者各有 8 条 abuse 被预测为 normal；朴素贝叶斯不出现该方向的不一致，
但有 5 条 ad 被预测为 abuse。上述是对混淆矩阵的描述，不是已验证的语义成因。
四个配置均无未知单字、无全零特征，不能将这些不一致归因于未登录字符，
也不能由字符覆盖完整推断模型已经理解语义。

测试集有 43 行属于同文异标签组。按每个正文组内最多标签频数计算，
任何确定性纯文本分类器至少产生 9 条存储标签不一致；该数使用测试标签，
仅用于解释数据冲突，不参与训练、预测、选参或构造基线模型。
本次四个模型在这些冲突行上均有 9 条不一致，决策树的全部不一致均在其中。
达到这一存储标签下界不代表语义审核完全正确或可推广到新数据。
报告同时分解 label_source 的行数和不一致数；来源标记不是人工标注质量裁决。

这是已被历史实验使用过的测试集，不能称为新的独立最终评估；
若据此调整方案，需新增最终留出数据。未根据历史分数差声称修复提升了效果。
精确正文隔离不处理近似模板或语义重复，人工复标与逐条语义错误裁决仍待完成。
原始六表、旧分类报告、网格报告和训练日志保持不变。

## 17. K-Means 初始化与首轮更新

第十四次功能提交修正单簇提前退出问题：旧实现先把标签填成 0，
第一次分配仍全为 0 时会直接返回随机样本质心，未计算均值。
现在首次总会完成分配和均值更新；例如输入 0、2、10 且 k=1，
返回均值 4、平方误差和（SSE）56，而不是随机选中的样本。

`kmeans(X, k, seed=42, iters=100, *, init='random')` 保留原有位置参数及三项返回值。
新增 `initialize_centroids(X, k, *, seed=42, init='random')`，两种模式如下：

| 初始化 | 规则 |
|---|---|
| random（默认） | 使用局部 NumPy 随机生成器，从不同样本行索引均匀无放回抽样 |
| kmeans++ | 首行均匀抽样，后续按样本到已有质心的最小平方距离采样 |

K-Means++ 的距离权重先除以最大值再归一化，避免概率求和溢出。
全部距离为零时按原行序选首个未选索引，不额外消耗随机数，不会无限重试。
不同索引可能是相同坐标；当不同样本值少于 k 时仍可能产生空簇。
两种模式均复制返回质心，不修改输入或全局随机状态；复现要求相同行序、种子和数值环境。

X 必须是非空、二维、有限的实数数值矩阵；k 为 1 到样本行数的整数，
seed 为非负整数，iters 为正整数，均拒绝布尔值和浮点伪整数。
错误输入抛出 ValueError；有限输入的距离或 SSE 超出浮点范围时抛出 FloatingPointError，
不静默返回 NaN/Inf，也不隐式缩放数据来改变距离定义。

每轮先最近质心分配，再按成员均值更新。比较实际的前次分配后才允许停止；
并列距离选首个质心。结束时重新分配一次，确保返回的标签是返回质心的最近分配，
inertia 为相同标签/质心对应的 SSE。达到迭代上限时可能尚未收敛，
最终质心不保证等于重新分配后的簇均值；第 18 节增加可选的收敛状态与恢复诊断。

在项目根目录运行独立诊断：

```powershell
./.venv/Scripts/python.exe scripts/analyze_cluster_initialization.py --data-dir data --output reports/cluster_initialization.json --markdown-output reports/cluster_initialization.md
```

该入口不调用旧的 --cluster 写出流程，只生成新的[初始化诊断报告](reports/cluster_initialization.md)。
输出路径保护、退出码和 JSON/Markdown 分别写出的规则沿用前述报告入口。
报告使用全部交互构造 320×60 二值矩阵，沿用旧分群入口的 `R / (row_l2_norm + 1e-9)`
float32 归一化，含 1 个零交互用户；聚类内部转 float64，不额外标准化或删除用户。
固定 k=2、seed=42、最多 100 次更新，两种初始化各运行一次：

| 初始化 | 初始 SSE | 最终 SSE | 簇大小 |
|---|---|---|---|
| random | 374.983080 | 205.130228 | 169 / 151 |
| kmeans++ | 366.113152 | 205.130228 | 169 / 151 |

JSON 保留未舍入数值、初始/最终质心、所有用户簇编号、源内容及实现指纹和环境版本，
源文件指纹按 LF 换行计算。本次未自动选择初始化、k 或种子。
这是全量交互上的描述性拟合，不是留出性能；单次运行不能证明某种初始化通常更优，
也不能以新旧报告分数差声称改进。原始六表和历史分群/分类报告保持不变。
本节 v1 初始化协议显式使用 keep 策略，保留空簇原质心；新空簇恢复见第 18 节。
已保存的初始化报告是第十四次功能提交的快照，其源文件指纹对应当时实现。
当前代码仍复现其数值结果；重新运行会记录当前实现指纹和最新说明，不覆盖旧快照。

## 18. K-Means 空簇恢复与重复点

第十五次功能提交把 `kmeans` 的默认空簇策略改为 `empty_action='farthest'`，
保留 `empty_action='keep'` 用于复核旧策略。默认仍使用 random 初始化、返回
`(labels, centers, inertia)`；原有位置参数保持兼容。显式设置 `return_info=True` 时，
返回第四项诊断字典，包含更新次数、停止原因、请求/实际簇数、不同坐标数、
剩余空簇以及每次恢复的迭代、簇编号、样本行索引和恢复前平方距离。

每轮先更新非空簇均值，再按空簇编号递增恢复。候选点是到当前非空均值和本轮已恢复
质心的最小平方距离最大的样本；并列按原始行序首项选择。每补入一个质心便更新候选距离，
避免重复选择相同的正残差点。单点簇自身残差为零，不会在存在正残差候选时被选中。
不强行修改标签、不给重复点加扰动、不消耗额外随机数；完成后按最近质心重新分配。

如果最大残差为零，本轮停止恢复并记录 `no_positive_squared_distance`。
当不同坐标少于 k，固定首项处理并列的最近分配不能产生 k 个非空簇；
结果明确报告实际簇数和空簇编号，不把稳定的退化结果冒充为完整 k 簇。
浮点距离本身仍受数值精度限制，没有额外引入“足够接近即相同”的阈值。

`converged=True` 仅表示一次完整均值更新/恢复后分配不变，不能保证 k 个非空簇或全局最优。
更新预算用尽且分配变化时为 `converged=False`、`stop_reason='iteration_limit'`。
最终标签始终对应返回质心的最近分配，inertia 为同一结果的 SSE；
预算不足时质心未必等于最终分组均值。`n_iter` 只计实际完成的均值更新/恢复轮数。

```powershell
./.venv/Scripts/python.exe scripts/analyze_cluster_empty.py --data-dir data --output reports/cluster_empty.json --markdown-output reports/cluster_empty.md
```

[空簇诊断报告](reports/cluster_empty.md)固定 seed=42、random 初始化，对照 keep 和 farthest，
不依据结果搜索种子或更改参数。四个合成小样例是独立的算法回归输入，不替换项目数据：

| 样例 | 旧 keep | 新 farthest |
|---|---|---|
| 0、0、0、0、10、20，k=3 | 实际 2 簇，SSE=50 | 实际 3 簇，SSE=0 |
| 四个相同点，k=3 | 实际 1 簇 | 实际 1 簇，记录无法继续恢复 |
| 0、0、10、10，k=4 | 实际 2 簇 | 实际 2 簇，记录剩余空簇 |
| 第一例但只更新一轮 | 实际 2 簇，分配稳定 | 实际 3 簇、SSE=25，尚未收敛 |

同一报告还记录全量 320×60 项目交互、固定 k=2 的描述性对照。
此轮两种策略均没有触发空簇恢复，SSE 同为 205.130228，不能声称项目数据效果提升。
JSON 保留小样例、质心、标签、未舍入指标、实现指纹与环境版本；行索引从 0 开始。
输出保护和退出码沿用前述报告命令。原始六表、旧初始化报告及所有历史模型报告保持原样。
多种子稳定性、k 对照和轮廓系数校验见第 19 节；用户分群解释见第 20 节。

## 19. 多种子 K-Means 对照与指标校验

第十六次功能提交修正 `choose_k` 对每个 k 调用两次 K-Means 的问题：
现在一次拟合同时提供标签、轮廓系数和 SSE，避免重复训练及指标来源分离。
原有返回格式仍为 `(k, silhouette, inertia)` 列表，按候选顺序输出；
候选必须是互不重复的 2..n-1 整数，空候选和未定义分区显式报错。
该便捷接口仍是单种子，完整多种子实验使用下述独立入口。

`silhouette_samples(X, labels)` 返回逐样本欧氏轮廓系数，`silhouette` 返回其平均值。
a 是到同簇其他样本的平均距离，b 是到其他各簇平均距离的最小值，
逐点取 `(b-a)/max(a,b)` 后按样本平均，使用欧氏距离而非平方距离。
单点簇及 a=b=0 均记 0；实际簇数必须为 2..n-1，
单簇及每个样本各自成簇的整体分区抛出 ValueError，不再记成伪造的 0。
标签允许任意整数编号，但必须是一维、与样本对齐；浮点/布尔/字符串标签无效。
手算样例 0、2、10、12 分为前后两簇时，逐点为 9/11、7/9、7/9、9/11，均值 79/99。

`adjusted_rand_index(left, right)` 用样本对计数实现调整兰德指数（ARI），不依赖 sklearn。
它不受簇编号交换影响；完全相同的分区为 1，随机基准附近为 0，允许负数。
例如 `[0,0,1,1]` 与 `[0,1,0,1]` 的 ARI=-0.5；相同的单簇/全单点分区约定为 1。
ARI 一致仅表示分配可复现，不证明分类、推荐或语义效果更好。

```powershell
./.venv/Scripts/python.exe scripts/run_cluster_grid.py --data-dir data --output reports/cluster_grid.json --markdown-output reports/cluster_grid.md
```

在运行前固定 2 种初始化 random/kmeans++ × k={2,3,4,5,6,8} × seed={0,7,21,42,99}，
共 60 次运行、12 个组。每次最多更新 100 轮，使用 farthest 空簇恢复；
沿用全量 320×60 二值交互的行归一化特征，包含零交互用户，无额外标准化。
不依据结果增加种子、改变 k 网格、合并重训或丢弃不好的运行。

[完整实验报告](reports/cluster_grid.md)和 JSON 记录每次标签、质心、未舍入指标、
恢复记录、更新次数与停止原因，以及每个初始化/k 组的全部十对种子 ARI。
轮廓均值/总体标准差和 SSE 摘要覆盖全部五个预定种子；总体标准差使用 ddof=0，
不是独立数据集的置信区间。退化分区保留记录且轮廓系数记 null；
不收敛或未达到请求 k 的运行也保留，但整组不参与选择，不能剔除坏种子后选优。
任何数值失败会使整轮报告失败，不输出部分“最优项”。

只有五个种子全部收敛、达到请求 k 且轮廓系数有定义的组可以选定。
按未舍入轮廓均值较大、总体标准差较小、k 较小，再按声明初始化顺序处理完全并列。
代表运行在选定组内按 SSE 最小选取，完全相同保留首个声明种子，不按最高单次轮廓系数挑种子。
本次选定 g001（random、k=2），轮廓均值约 0.143347、总体标准差约 0.000062、
组内 ARI 均值约 0.987524；代表运行 r002（seed=7）。
k=2 两种初始化的轮廓汇总指标完全相同，固定首项规则不表示 random 更优。

新增 `kmeans(..., return_info=True, record_history=True)`，将初始化（iteration=0）
和每次完成更新后的 SSE、实际簇数、当轮恢复数写入诊断中的 history。
日志数量为 n_iter+1，最后一项对应返回模型；开启日志不改变参数、分配或停止点，
不按曲线早停、不选择中间检查点。record_history 默认关闭，启用时必须同时请求 return_info。
本节保存全量收敛轨迹，曲线展示与用户分群解释见第 20 节。

这些结果是同一全量数据上的内部选参分数，不能当成留出性能或业务效果提升；
五个种子的一致性也不排除数据特征或距离定义带来的偏差。
原始六表、旧初始化/空簇及历史模型报告保持原字节；旧指纹对应生成时的实现版本，
当前代码继续核对旧数值，不覆盖历史快照。输出保护及退出码沿用已有报告入口。

## 20. 冻结用户分群解释与收敛曲线

第十七次功能提交直接读取已提交的 reports/cluster_grid.json，使用其中已选定的
g001 组代表 r002（random、k=2、seed=7），不重跑网格、不训练或重新挑选簇。
先核对全部 60 项清单、分配维度、日志、组汇总、ARI 与选择规则，
再核对源数据、实现、数值环境和特征指纹，按已保存质心复核代表运行的最近分配、均值、SSE 及轮廓系数。
核对失败则报告失败且 analysis 为 null，不输出部分画像。
指纹仅核对一致性，不证明来源真实性；冻结网格应是已审阅、纳入版本控制的输入。

```powershell
./.venv/Scripts/python.exe scripts/analyze_cluster_profiles.py --data-dir data --output reports/cluster_profiles.json --markdown-output reports/cluster_profiles.md
```

[分群分析报告](reports/cluster_profiles.md)给出全部成员编号、不同物品数分布、
每类去重用户-物品对及用户覆盖、全部物品质心权重，并列出每簇轮廓最低的五位用户供复核。
类别只在分群后关联 items.csv；年龄、学院、设备和生成器 group_id 均未进入特征或解释。

| 冻结簇 | 用户数 | 观察到的类别占比 | 相对全局的差值 |
|---|---|---|---|
| 0 | 168 | 讲座信息 34.987% | +12.000 个百分点 |
| 1 | 152 | 二手交易 39.245%、失物招领 39.419% | 分别 +16.769、+16.451 个百分点 |

这些是按去重交互对计权的描述，不是每位用户等权的兴趣调查、因果解释或未来偏好。
类别占比的分母是簇内所有去重用户-物品对，用户覆盖率的分母是簇人数；
不同类别覆盖率可以重叠。物品质心权重是行归一化特征的均值，既不是概率，也不等于物品覆盖率。
当前共 5,290 对二值交互；点击、收藏等事件已二值化，不据此推断喜欢程度，也未按噪声标记删行。
不赋予“学霸”“高价值”等未经验证的人群标签。

零交互用户 u0320 落在簇 0，其分配仅来自零向量到质心的距离，缺乏兴趣证据。
簇 0 中有三位用户的轮廓值低于 -1e-8，应作为边界样本复核；
float32 归一化下零交互用户的轮廓值约 -2.49×10⁻⁹，不视作明显的负轮廓证据。
接近零的数值（绝对值不超过 1e-8）只在表格中显示为 0，JSON 保留原始分数、严格负数及近零计数。
展示阈值不参与训练、选参或改写旧指标。两簇 168/152 来自已选代表 seed=7，
与早期初始化诊断 seed=42 的 169/151 属于不同固定运行，不是数据删改。

安装可选绘图依赖后，从已有网格导出收敛曲线：

```powershell
./.venv/Scripts/python.exe -m pip install -r requirements-plots.txt
./.venv/Scripts/python.exe scripts/plot_cluster_grid.py --input reports/cluster_grid.json --output reports/cluster_grid.png --data-dir data
```

![全部 60 次固定 K-Means 运行的 SSE 曲线](reports/cluster_grid.png)

12 个面板按网格声明顺序展示，每个面板包括全部五个预定种子。
横轴是完成更新次数（0 为初始化），纵轴是线性 SSE；各面板坐标范围独立，不横向比较斜率。
每条曲线保留初始化、每次更新和最终点，长度按实际停止轮数展示，不补齐、不删尾、不按曲线挑选检查点。
图中快速下降只说明本次样本的拟合过程，不能证明全局最优、语义价值或业务效果提升。

输出后缀还可设为 .svg 或 .pdf。绘图只消费 JSON，不读取 CSV、不训练模型；
缺失运行、日志缺轮/错序、非有限数值、明显上升的 SSE、末项与最终模型不符或选择/汇总不一致均拒绝绘图。
不能覆盖输入 JSON、源数据目录或指向源 CSV 的链接；源数据不在默认目录时应传 --data-dir。
绘图缺少依赖、输入或输出失败返回退出码 2，成功为 0；Matplotlib 仍不进入核心训练与服务依赖。
分群报告入口沿用已有 JSON/Markdown 输出保护与退出码，并额外保护冻结网格及其软/硬链接。

本项完成描述性分群解释和曲线展示，不是独立用户反馈或留出验证。
当前全部画像与指标均来自拟合时的全量数据，不能声称推荐增益；
后续推荐算法、冷启动和消融实验仍需各自实现。原始六表、冻结网格及所有历史报告保持原样。

## 21. MF 同状态更新与全局 L2 目标

第十八次功能提交修正 MF 先更新用户向量、再用新用户向量更新物品向量的问题。
每对交互先复制旧 p、q，误差及两个梯度都从同一旧状态计算，再同时写回。
原注释写全矩阵重建，但实现只遍历正交互；现明确采用下述正交互目标：

```text
Ω = {(i,j): R[i,j] > 0}
L = 0.5 * ΣΩ (p_i·q_j - R[i,j])² + 0.5 * lam * (Σi ||p_i||² + Σj ||q_j||²)
e = p_i·q_j - R[i,j]
g_p = e*q_j + (lam / 用户 i 的正交互度数)*p_i
g_q = e*p_i + (lam / 物品 j 的正交互度数)*q_j
p_i, q_j = p_i - lr*g_p, q_j - lr*g_q
```

R=0 表示未观测，不作为负样本重建；正值为目标而非置信权重。
损失取和而非平均；旧版每对都施加完整 lam，会使正则按交互度重复计权。
现在按各自度数分配 L2，零度因子每轮另做一次 `factor *= 1-lr*lam`。
在同一参数状态累加分量梯度可得全局梯度；实际依次更新是增量梯度，
每轮不等于一次全批梯度下降，不保证任意学习率下单调下降、收敛或全局最优。

手算：单用户单物品，R=1、p=0.2、q=0.4、lr=0.1、lam=0.5，
e=-0.92、g_p=-0.268、g_q=0.016，一步后 p=0.2268、q=0.3984。
专项测试还用独立标量目标的中心差分核对全部因子梯度，并核对逐对更新和正则分量求和。

`MF(k=16, epochs=60, lr=0.01, lam=0.05, seed=42, *, record_history=False)`
保留原有位置参数，固定行序遍历正交互，不打乱、不采负样本、不加偏置。
矩阵必须非空、二维、有限、非负；k/epochs 为正整数、seed 为非负整数，
lr>0、lam>=0，拒绝布尔参数和数字字符串。数值溢出明确失败；失败重训保留原已拟合状态。
`score(R)` 要求已拟合及相同用户/物品维度，返回原始因子内积，不负责过滤已读候选。

开启 `record_history=True` 后，`history_` 记录初始化及每轮末目标、重建项、L2 项和
两类完整梯度范数；`n_iter_` 记录完成轮数，`optimizer_version_` 标识目标与更新协议。
开启记录不改变更新，不按曲线早停或挑选检查点。

```powershell
./.venv/Scripts/python.exe scripts/analyze_mf.py --data-dir data --output reports/mf_optimizer.json --markdown-output reports/mf_optimizer.md
```

[独立 MF 诊断报告](reports/mf_optimizer.md)沿用固定 seed=42、每用户 20% 正交互留出，
少于两对者全入训练，其余留出 `max(1, floor(度数*0.2))` 对。
5,290 对中训练 4,320 对、留出 970 对，交集为零；只在训练矩阵上拟合和计算损失，
留出只核对数量与掩码指纹，不生成预测或排名指标。
固定 k=16、epochs=40、lr=0.01、lam=0.05，生成 41 条状态：

| 状态 | 训练目标 | 重建项 | L2 项 |
|---|---|---|---|
| 初始化 | 2168.646932 | 2167.115026 | 1.531906 |
| 40 轮后 | 13.562215 | 5.439051 | 8.123165 |

JSON 保留未舍入日志、数据/实现/划分指纹和 Python/NumPy 版本，末条与最终因子重新计算核对。
报告命令沿用 JSON/Markdown 输出保护与退出码。训练有一位零交互用户，
纯正则更新后残留的随机向量没有兴趣证据，不能视为已解决冷启动。
仅正交互重建不足以约束未观测候选排序，目标下降不能证明 P@K 或泛化提升。
SocialMF 更新/社交正则、排名指标和公平留出评估仍待后续修复；
原始六表及旧推荐成绩保留，不能用新旧目标或历史排名差声称效果改进。

## 22. SocialMF 社交正则与同步更新

第十九次功能提交修正旧版社交项加上差向量、将相连用户推远的问题。
旧版还逐用户更新、混用新旧状态，且继承了 MF 的两类因子更新与正则计权问题。
现在沿用第 21 节的正交互/全局 L2 更新，每轮末增加一次同步社交梯度下降。
社交目标及系数明确为：

```text
L_total = L_MF + alpha/4 * Σ所有有序边 W[u,v] * ||P[u]-P[v]||²
A = (W + W.T) / 2，去掉对角线
L_graph = diag(A 的行和) - A
g_social = alpha * L_graph @ P
P_new = P - lr * g_social
```

对称 W 的一条无向边只贡献 `alpha/2 * W[u,v] * ||P[u]-P[v]||²`，
避免把矩阵双向存储再当两条完整无向边计算。非对称 W 按上述平均约定处理，
梯度同时包含入边和出边，不保留方向含义；它是相似性约束，不是有向信任模型。
自环差值为零，不参与更新；没有度数归一化。旧目标注释的比例与新协议不同，
同一个 alpha 数字不能解释为完全相同的旧正则强度。

全部用户梯度先从同一份 P 计算完，再统一写回；Q 不受社交项直接更新。
每轮依次完成 MF 增量步骤和一个社交步骤，不是对总目标做一次全批梯度下降。
不保证任意步长下目标单调下降、收敛或全局最优；高连接度可能要求更小步长。

手算 R 全零、lam=0、P=(0,2)、对称边权 1、alpha=0.5、lr=0.1：
社交损失为 1，梯度 (-1,1)，同步更新后 P=(0.1,1.9)、社交损失 0.81。
只有单向 W01=1 时，平均边权为 0.5，两端梯度 (-0.5,0.5)。
独立中心差分按原始有序 W 标量求和核对全部因子梯度；另验证用户重排一致性、
社交步保持用户向量均值、边权/alpha 线性缩放、自环和孤立用户。

`SocialMF(k=16, epochs=60, lr=0.01, lam=0.05, alpha=0.6, seed=42, *, record_history=False)`
保留原位置参数，输入 R/训练失败/评分的规则沿用 MF；W 必须是与用户数对齐的
有限、非负实数方阵，alpha 为有限非负数，拒绝布尔值及数字字符串。
`record_history=True` 额外记录社交损失、总目标及完整梯度范数，初始化到最终共 epochs+1 条。
开启记录不改变因子；`alpha=0`、空图或只有自环时，与相同配置 MF 的因子逐元素完全一致。
失败重训保留已拟合模型，非法输入或数值溢出不会发布部分结果。

```powershell
./.venv/Scripts/python.exe scripts/analyze_social_mf.py --data-dir data --output reports/social_mf_optimizer.json --markdown-output reports/social_mf_optimizer.md
```

[SocialMF 训练诊断报告](reports/social_mf_optimizer.md)使用与 MF 相同的固定 seed=42 划分：
训练 4,320 对、留出 970 对、交集为零。图直接读取 social.csv 的 971 条边，
沿用基线 float32 双向赋权，0 位孤立用户；不从交互或留出推导边，不改变六张 CSV。
固定 k=16、40 轮、lr=0.01、lam=0.05，分别记录 MF、SocialMF alpha=0、SocialMF alpha=0.6。
每项保留 41 条日志，末条按最终因子重算全部损失和梯度核对。
alpha=0 与 MF 因子完全相同，总目标均从 2168.646932 到 13.562215；
alpha=0.6 的自身总目标从 2228.766401 到 19.142388，末条重建/L2/社交项
分别约 1.960832、7.359899、9.821658。不同 alpha 的目标不同，不能据总目标大小给算法排名。

本项只验证公式、更新与训练过程；不调用推荐评分、P@K 或冷启动指标，
训练损失下降不证明排序、泛化或社交增益。零交互用户有邻居时可获得邻居信号，
无交互且无边时只有 L2，随机残余没有兴趣证据；实际效果仍需公平留出和冷启动分层评价。
关系可靠性、排名指标、验证集选参和消融仍待后续完成。

JSON 保留全部未舍入日志与数据/实现/环境/图/划分指纹；输出保护和退出码沿用报告入口。
上一节 MF 报告保留为当时提交的快照：共享 recommend.py 的文件指纹已变化，
其全部数值及其他协议字段继续复核，不覆盖旧快照。原始六表、冻结网格和历史推荐报告保持原样。

## 23. 推荐排名指标与零/少交互评价

第二十次功能提交统一离线排名规则：全物品候选中先排除训练已交互项，
按分数降序、规范物品列编号升序处理并列，不采负样本，不只保留正分物品。
候选不足 K 时返回全部候选，不用已读补足；负分、全零分均合法。
只在有留出正样本的用户上计算指标，无留出者保留人数及逐用户记录，不计入均值。

| 指标 | 定义 |
|---|---|
| P@K（主指标） | 每用户命中数 / 请求的 K，再按可评用户宏平均；不足 K 的空位算未命中 |
| P@返回数 | 每用户命中数 / 实际返回条数，再按可评用户宏平均 |
| 宏 R@K | 每用户命中数 / 留出正样本数，再按可评用户平均 |
| 微 R@K | 所有可评用户命中总数 / 留出正样本总数 |
| 命中用户率 | 至少命中一次的可评用户数 / 可评用户数 |

空可评集合的指标记 `null`，与有目标但零命中的真实 0 区分。
例如两位可评用户分别留出 1/2 个物品、Top-3 命中 1/2 个，实际返回 3/2 条：
主 P@3=(1/3+2/3)/2=0.5，P@返回数=(1/3+1)/2=2/3，宏/微召回均为1。
若还有两位没有留出目标的用户，不把这两人计入分母。

`evaluate_ranking(training, heldout, scores, k=10, *, cold_threshold=3)` 返回完整汇总与逐用户清单。
三矩阵必须对齐、非空；训练/留出须为二值且正样本不相交，分数须为有限实数，
即使训练已读位置的分数非有限也拒绝输入。K/阈值须为正整数，拒绝布尔值。
大整数分数保留原生排序，不通过取负溢出或转浮点造成错误并列。

`precision_at_k` 返回上述主 P@K，`recall_at_k` 明确返回微召回；
`cold_start_users` 返回训练度数小于阈值群体的主 P@K 和可评人数。
无可评用户时前两者返回 None、后者返回 `(None, 0)`；旧版用全部用户/全部低度用户作分母的行为已改变。
这三个函数使用同一评价核心，避免排序和分母各自实现。

按训练不同物品数分为 zero=0、sparse=1–2、warm>=3，三组互斥；cold=zero+sparse 是重叠汇总。
原固定 seed=42 划分仍为训练 4,320 对、留出 970 对，320 人中只有 317 人有留出目标。
zero 有1人但0人可评；sparse 有19人、17人可评；warm 有300人且全可评。
因此原“20 名冷启动”不能当作20名可评价的真正零历史用户。

```powershell
./.venv/Scripts/python.exe scripts/evaluate_recommendations.py --data-dir data --output reports/recommendation_evaluation.json --markdown-output reports/recommendation_evaluation.md
```

[固定推荐与冷启动报告](reports/recommendation_evaluation.md)使用 Popularity、ItemKNN(topk=30)、
MF/SocialMF(k=16,epochs=40,lr=0.01,lam=0.05,seed=42)，SocialMF alpha=0.6。
所有算法共用同一场景训练/留出矩阵，直接读取固定的971条 CSV 社交边，不选参、不按结果重排算法。
原场景的整体主 P@10 依次为 0.127760、0.217350、0.154890、0.176656；
可评少交互组分别为 0.035294、0.052941、0.029412、0.029412。
这些数字只描述本次配置及划分，旧分母/并列规则/优化器不同，不能用新旧分差证明修复带来增益。

另一个场景用固定 seed=2026，从原训练度数>0的用户中抽取20人；抽样不看留出标签、社交度数或成绩。
清空这20人的全部训练历史，把其全部已观测物品移入留出；其他人的划分不变。
重建热门度、物品相似度及因子模型，清空的交互不进入任何算法训练。
该场景为训练4,067对、留出1,223对；zero 共21人、20人可评、312个留出正样本，原本无交互者仍不可评。
zero 的主 P@10 依次为0.300000、0.260000、0.215000、0.370000。
此场景的目标数和训练证据已改变，不能把跨场景分差解释成改进。

模拟用户仍是已知身份且保留外部社交关系，是传导设置，不是未知身份、无关系或未来时段实验。
零历史 ItemKNN 全零分只按物品编号排序，没有个性化兴趣证据；MF 只有 L2 的随机残余也没有兴趣证据。
Popularity 是全局热度；SocialMF 可以使用邻居信号，但单次20人比较不证明因果社交增益、统计显著性或真实冷启动效果。
所有结果来自同一合成数据，原留出也已有历史使用，不能声称新的独立最终评估。
下一项参数搜索只能在训练/验证数据上进行，并需另设最终留出。

JSON 保存两场景交互清单、用户/物品映射、逐用户Top-K/命中/候选数/度数、所有分层分母和未舍入指标，
以及源数据/实现/图/划分/环境指纹。输出保护和退出码沿用报告入口。
旧 `ml/train.py --recommend` 入口仍会写出历史 recommend 报告；本项复现请使用上述独立命令。
原始六表、旧推荐报告、冻结网格和 MF/SocialMF 训练快照保持原样；共享文件指纹变化按各自提交解释，
回归测试继续核对训练快照的全部数值和其余协议字段。

## 24. 推荐固定参数网格与验证集选参

第二十一次功能提交新增独立网格入口，保留第 23 节的固定配置评价。
先沿用 seed=42 的每用户20%历史留出，再从剩余交互中用 seed=2027 划出20%验证：
每阶段度数小于2时全部保留，其余留出 `max(1, floor(度数*0.2))`。
最终训练3,539对、验证781对、历史留出970对，两两正交互交集为零、合计5,290对。
完整用户/物品映射、每用户三份清单、度数及指纹均写入新报告。

验证有310位可评用户；热门度、物品相似度、因子拟合和 `score` 的历史输入都只使用训练矩阵。
历史留出只核对数量/划分，不按其标签生成评价指标。全目录评价仍对所有未训练物品打分，
其中包含未标注的历史留出物品；不排除它们或使用其标签改变候选排序。
社交图固定为原 CSV 的971条双向边，不从验证或历史留出推导关系。

| 模型族 | 固定参数范围 | 候选数 |
|---|---|---|
| Popularity | 无待调参数 | 1 |
| ItemKNN | topk=10、30、60 | 3 |
| MF | k=8/16、lr=0.005/0.01、lam=0.01/0.05 | 8 |
| SocialMF | 同一MF核心网格 × alpha=0/0.3/0.6 | 24 |

共36个候选，全部因子模型固定40轮、seed=42，不更换种子或根据成绩扩展网格。
每个alpha使用相同核心配置；模型族总候选数和运行时间不相等，不能称为等调参预算的算法优劣比较。
alpha=0控制项独立拟合，其8组评分指纹与对应MF完全一致，有小样例及项目报告复核。

按未舍入的整体主 P@10、宏 R@10 依次选参；完全相同保留声明顺序首项。
同时冻结每个模型族的选定配置，保留全部候选，不按冷启动子集、微召回、耗时、训练损失或历史留出成绩选参。
不早停、不挑中间检查点、不把训练和验证合并重训。任一候选失败则整轮失败，
只报告失败候选编号及诊断状态，不静默删掉失败项后给出“最优”。

```powershell
./.venv/Scripts/python.exe scripts/run_recommendation_grid.py --data-dir data --output reports/recommendation_grid.json --markdown-output reports/recommendation_grid.md
```

[推荐验证网格报告](reports/recommendation_grid.md)保留全部36项，以下为各模型族的验证集选定项：

| 候选 | 模型 | 配置 | 验证 P@10 | 验证宏 R@10 |
|---|---|---|---|---|
| c001 | Popularity | 默认 | 0.082258 | 0.273181 |
| c004 | ItemKNN | topk=60 | 0.149032 | 0.540081 |
| c006 | MF | k=8、lr=0.005、lam=0.05 | 0.107742 | 0.380443 |
| c018 | SocialMF | 同c006，alpha=0.6 | 0.114839 | 0.419681 |

整体按声明规则选定 c004；本次没有两个选择指标均相同的整体并列项。
这些都是同一验证集上的选参分数，存在选择偏差，不是最终测试成绩，不声称统计显著性或算法的一般优势。
其中c005/c006的主P@10相同，宏召回不同，说明第二级选择规则确实参与选定。
训练证据和目标集合与第23节不同，不能把两份报告分差归因于调参带来的泛化提升。

JSON保留全部未舍入总体/分层指标、每用户命中数、评分及Top-K指纹、三份划分清单和源数据/图/代码/环境指纹。
按训练度数统计zero/sparse/warm/cold，空可评组记null，仅用于诊断，不用于选参；
本项不依据上次模拟零历史20人的成绩调整网格，也不重新评估该场景。
复现测试独立核对热门度排名、分母、每用户命中汇总、未舍入选择与alpha=0对照；
模型调用追踪验证全部36次拟合/评分只消费训练历史，指标只消费验证标签。

原970对留出已有历史使用，本次不再据其成绩做决定，也不能把更换随机划分称作新的独立最终测试。
真正最终评估仍需独立收集新数据；关系可靠性、时间泄漏、真实用户反馈及因果社交贡献未验证。
本次只完成固定网格、验证集选参和可复核报告，后续消融及解释需另行实现。
输出保护/退出码沿用独立报告入口；原始六表、已有评价、冻结网格和所有训练快照保持原样。

## 25. 冻结 SocialMF 的单因素消融

第二十二次功能提交固定上一节SocialMF族内选定项c018，完成五项对照；
整体选定项仍是ItemKNN c004，消融不重新排名或更换选定配置。
固定k=8、lr=0.005、lam=0.05、alpha=0.6、epochs=40、seed=42，
训练3,539对、验证781对、历史留出970对，沿用同一全目录候选和并列规则。
只用训练历史拟合与评分，只按验证标签计算指标，不按历史留出标签计算成绩。
全部未训练物品仍参与排名，其中包括历史留出物品；不利用其标签改候选。

```powershell
./.venv/Scripts/python.exe scripts/analyze_recommendation_ablation.py --data-dir data --output reports/recommendation_ablation.json --markdown-output reports/recommendation_ablation.md
```

先核对冻结36项的清单、全部逐用户命中汇总、分层分母、选择规则及数据/代码/环境/图/划分指纹，
再独立拟合匹配MF c006和完整SocialMF，重现冻结评分、Top-K指纹与全部验证指标后才继续对照。
共7次拟合，不重跑网格、不扩大参数或种子范围、不合并训练/验证重训。
任何核对或运行失败都不输出部分分析；一致性核对不构成快照来源真实性证明，冻结输入应来自已审阅版本。

[推荐消融报告](reports/recommendation_ablation.md)保留全部运行及逐用户配对差异。
以下均有310名可评用户；差值方向为“对照减完整模型”，不以消融成绩重新选参。

| 运行 | 唯一改动 | 命中 | P@10 | 宏R@10 | 净命中变化 |
|---|---|---|---|---|---|
| full | 原始加权图及配置 | 356 | 0.114839 | 0.419681 | — |
| no_social | alpha=0 | 334 | 0.107742 | 0.380443 | -22 |
| empty_graph | 只清空图的边 | 334 | 0.107742 | 0.380443 | -22 |
| unit_weights | 原拓扑、正边权置1 | 354 | 0.114194 | 0.413193 | -2 |
| permuted_users | seed=2028固定置换图的用户映射 | 324 | 0.104516 | 0.363383 | -32 |
| no_l2 | lam=0，保留社交项 | 354 | 0.114194 | 0.417262 | -2 |

no_social和empty_graph均与匹配MF的用户/物品因子逐元素完全相同。
关闭社交项后，20人命中增加、252人不变、38人减少，合计净少22次；
固定置换图映射后，6人增加、265人不变、39人减少，合计净少32次。
JSON同时记录所有人的Top-K/命中差、zero/sparse/warm/cold配对分母和差值、图统计/指纹及完整置换映射。
空可评组指标为null，不记作0。

单位边权还会改变总社交强度，不能把分差只归因于边权排序。
固定置换保留全局拓扑和权重，不保持每个具体用户的度数，只是一次负对照，不是置换显著性检验。
情境特征尚未接入这些推荐算法，因此没有虚构“去掉情境”实验；关闭L2也不等于关闭社交正则。
本次复用选参验证集，存在选择偏差；单划分、单初始化、单个固定置换不能证明泛化改善、
因果社交贡献、统计显著性或真实冷启动效果。历史留出已有使用，最终评估仍需独立新数据。
原始六表、冻结推荐网格及旧报告保留；两种输出都禁止覆盖原始数据、冻结输入及其硬链接别名。

## 26. 与线上评分一致的推荐解释

第二十三次功能提交将推荐理由改为可重建的ItemKNN贡献，替换按类别生成的泛化理由。
线上仍使用ItemKNN(topk=30)及全部已观测CSV历史；未将它替换成离线网格选定的topk=60。
候选过滤、评分、并列顺序、新内容补位和发布后缓存失效规则沿用原流程。
解释由已核对证据生成确定性文字，推荐接口不调用LLMClient.explain；审核仍使用原有模型客户端。

对未读候选j，每条已观测历史h的贡献为 `R[u,h] * effective_S[h,j]`。
`effective_S`直接调用真实评分器的 `score(identity)` 取得，包含其逐行topk裁剪和并列行为，
不能用未裁剪余弦、按列挑邻居或相同类别替代。正贡献按贡献降序、历史物品列编号升序展示最多3项，
另列未展示部分合计，全部贡献重建未舍入评分；原接口score仍保留4位小数。
评分器为float32，贡献复核为float64，按rtol=5e-6、atol=1e-7核对，并显式记录残差。

接口契约更新为0.3.0，推荐对象新增必需的evidence；使用严格字段清单的旧客户端需适配。
原页面已对reason转义并展示，现在可直接看到历史内容编号及分值贡献；后续页面工作可展示更多结构化细节。

| evidence字段 | 含义 |
|---|---|
| model / status / model_topk | 实际解释对象、证据状态及线上邻居预算 |
| raw_score / reconstructed_score / score_residual | 未舍入评分、全部贡献合计、两者差值 |
| history_count / positive_contribution_count | 观测历史条数、保留的正贡献条数 |
| sources | 最多3项，每项含原始物品编号/标题、交互值、保留相似度及乘积贡献 |
| displayed_contribution_sum / omitted_contribution_sum | 展示与未展示贡献合计，两者之和重建全部贡献 |
| protocol / ranking_policy | 解释协议及实际并列策略 |

四种状态分别是supported、no_history、no_positive_contribution、new_content。
零历史/无保留正贡献明确写“暂无个性化依据”；新发布内容尚无模型交互特征，评分0，来源列表为空。
零分同分时新内容优先，新内容按发布编号倒序，原始内容按物品列编号升序；不会编造邻居或类别兴趣。
来源乘积、合计、状态、条数、有限值、4位显示评分和自引用边界均验证，首次生成先验证再缓存，
缓存命中继续经过HTTP响应校验。无法核对的首次生成返回503且不写缓存，不静默补出理由。
当前只支持实际线上ItemKNN及新内容补位；切换MF/SocialMF等模型需另行实现相应解释，不能套用此协议。

```powershell
./.venv/Scripts/python.exe scripts/analyze_recommendation_explanations.py --data-dir data --output reports/recommendation_explanations.json --markdown-output reports/recommendation_explanations.md
```

[推荐解释审计](reports/recommendation_explanations.md)覆盖原始目录每用户最多10条，共3,079条推荐：
3,069条有正贡献，10条来自同一零历史用户，10名用户没有未读候选；最大绝对评分重建残差约2.5332e-6。
JSON保留全部推荐及证据、环境/实现/源数据/有效相似度/评分指纹；审计不读取在线数据库或留出标签，
不报告准确率、泛化提升或新的最终成绩。新内容与真实存储、零分顺序及缓存的结合由接口测试覆盖。
测试含手算加权贡献、被裁剪的原始相似度不得充当证据、逐条独立余弦核对、缓存契约及失败不落缓存。
历史共现仅是评分的算术来源，不证明用户喜欢内容、类别、因果影响或社交贡献。
六张原始CSV、冻结推荐/分类/分群网格和旧报告保留；后续工作进入审核结构化输出契约与失败处理。

## 27. 审核严格JSON输出契约

第二十四次功能提交新增[审核输出契约v1](docs/审核输出契约.md)。客户端只接受一个完整JSON对象，
仅含label、confidence、evidence，拒绝重复字段、额外字段、非法标签、布尔/字符串置信度、NaN/Infinity，
以及代码围栏、解释前后缀、多个对象和不完整JSON。normal证据必须为空，其他标签必须非空白，最长2,000码点。
合法证据原样保留，不再用原文前缀覆盖远端证据，不修剪或自动修复非法返回。

远端moderate一次只请求一次，要求完整stop、字符串content且无非空refusal；不再因网络失败偷偷用mock，
也不因解析失败默认normal。契约错误映射502，网络/返回信封/截断/拒绝等不可用映射503；
失败发生在持久化、审核记录追加和缓存失效之前，不把失败当作放行或伪造的违规标签。
手动指定LLM_BACKEND=mock仍可离线演示；通用chat和兼容explain的旧降级行为未改为新失败协议，线上推荐不使用它们。

HTTP层复用同一验证器，并保留对替换客户端返回值的独立校验；原响应字段不变，审核记录与新响应使用同一约束。
置信度尚未校准，本项没有置信度阈值策略，结构合法normal仍按原流程发布。
提示要求正文作为数据，但不因此声称已防住提示注入；本项不验证证据在原文中的位置、相关性或标签语义。
此处记录首次契约实现的边界；后续重试和原文定位现已完成，见第28、29节；真实模型评估仍待完成。

```powershell
./.venv/Scripts/python.exe -m unittest discover -s tests -p test_moderation_contract.py -v
```

专项测试覆盖严格JSON、重复键、数值/长度/Unicode边界、远端信封与截断、无隐式mock、合法发布/拦截和失败无副作用。
HTTP边界另测真实客户端异常映射和状态保持；全部使用模拟返回或明确mock，不调用外部模型、不消费API额度。
六张原始CSV、全部冻结实验、历史llm.json/md及教师参考均保留；契约正确性不当作审核准确率提升。

## 28. 审核有界重试与显式离线参考

第二十五次功能提交新增[审核重试与降级说明](docs/审核重试与降级.md)。
单次moderate保持严格三字段契约，发布入口用run_moderation编排：默认最多3次主尝试（含首次），
每次socket超时10秒，退避0.25/0.5秒；次数限制1–3，超时大于0且不超过30，初始退避0–2秒，单次退避封顶2秒。
网络/超时、408/429/5xx、JSON/字段/信封错误和截断可重试；其他4xx、模型明确拒绝/content_filter立即终止。
合法normal或违规结果都立即采用，不按标签是否放行决定重试，不回放模型失败输出或改走其他远端服务。

默认LLM_MODERATION_FALLBACK=error，耗尽后返回502/503，不入库、不追加审核结果、不清缓存。
显式设为mock才在可重试失败耗尽后调用一次离线规则，标为fallback_mock / review_required，
即使规则给出normal也不发布，item_id=null且保留推荐缓存；没有假装审核通过或将失败伪造为违规标签。
直接选择mock（项目默认后端）仍可离线演示并按规则结果发布，标为mock / complete；远端成功标为remote / complete。

0.4.0接口在发布响应和审核记录中新增必需moderation：协议、来源/状态、主后端、主尝试/预算、
离线调用数、失败原因白名单和实际退避序列；依赖严格字段清单的旧客户端需要适配。
编排失败用X-Moderation-Attempts、X-Moderation-Retries和X-Moderation-Fallback-Attempts头记录次数，原detail字符串保留。
轨迹在每次调用内独立创建，不依赖共享last_result，不包含原文、原始失败输出、密钥或地址。
页面展示审核来源和次数；降级时明确“未发布，请稍后重试”，保留输入框原文。
这不是人工审核系统：没有裁决按钮、持久化草稿或自动补审，审核记录仍只保存在当前服务进程。

```powershell
$env:LLM_MODERATION_MAX_ATTEMPTS = '3'
$env:LLM_MODERATION_TIMEOUT = '10'
$env:LLM_MODERATION_BACKOFF = '0.25'
$env:LLM_MODERATION_FALLBACK = 'error'
./.venv/Scripts/python.exe app/main.py
```

socket超时不是整个请求的硬性墙钟期限；当前为同步编排，不宣称已有异步任务、总截止时间、熔断、限流或更快P95。
测试覆盖HTTP状态分类、退避边界、第二次恢复只发布一次、离线自身失败、并发轨迹隔离、真实HTTP响应验证及前端草稿保留。
全部测试使用模拟远端返回或明确mock，不调用外部模型、不消费API额度；原始六表及冻结实验、旧llm报告保留。
原文字面定位现已在第29节完成；语义正确性尚未验证，不能由重试成功率推断审核准确率或已防住提示注入。

## 29. 审核证据逐字定位

第二十六次功能提交新增[审核证据定位说明](docs/审核证据定位.md)。0.4.1保留现有HTTP字段，
要求非normal的证据为本次原文中的逐字连续引用，normal仍为空。
客户端、重试编排、显式离线降级、发布入口和审核记录响应各自核对，缺失引用用安全原因码
evidence_not_in_text进入既有重试预算；默认耗尽502，不发布、不追加记录、不改缓存。
不会用原文前缀掩盖非法证据，也不修剪、规范化、拼接或近似匹配引用。

定位函数返回首处引用的Python码点半开区间，重复引用不猜测模型指代；下标不作为新增HTTP字段。
离线规则共用标签/证据词表，优先级不变，证据改为真实命中的词；中性长前文之后的触发词也能回溯。
发布结果与审核记录可展开完整原文并安全高亮首处引用，页面自行定位，避免Python码点与JavaScript下标混用。
降级仍标明未完成审核，所有标签均不发布；原文与引用按文本转义，保留换行。

测试覆盖首尾/重复/重叠引用、2,000码点、Emoji/组合字符/空白、全部离线规则长前文、
替换客户端/降级/HTTP/记录响应边界、重试和前端注入字符。没有调用外部模型或更新历史报告。
字面存在不代表证据支持标签，normal空引用也不证明安全；没有新增置信度阈值、语义准确率或提示注入防护结论。
六表及冻结实验保留，真实后端验证、独立人工复标与模型评估仍待后续完成。

## 30. 审核后端接入检查

第二十七次功能提交新增[接入检查命令及说明](docs/审核后端接入.md)。默认只验证配置；
显式--connect才向选定端点发送一次固定合成句，没有重试、降级、真实用户数据或实验报告写入。
结果区分configured、offline_complete和remote_contract_complete，失败返回非零退出码，
不输出密钥、服务地址、模型ID、原始响应或模型证据，quality_evaluated始终为false。

```powershell
./.venv/Scripts/python.exe scripts/check_llm_backend.py
# 确认已设置自己的服务和模型后再执行，远端可能收费：
./.venv/Scripts/python.exe scripts/check_llm_backend.py --connect --timeout 10
```

配置显式值优先，不用预设掩盖空地址/模型；云端模式要求HTTPS与非占位密钥。
传输不跟随重定向，响应体超过1MiB即终止；错误配置、重定向和超限不进入重试或离线参考。
本地无鉴权服务不发送EMPTY认证头；其他HTTP分类与审核契约沿用既有规则，HTTP字段仍为0.4.1。
loopback HTTP测试覆盖真实请求体、认证头、路径、429/401、重定向、字节边界和CLI退出状态。
全部使用本机模拟服务或可控替身，不宣称已接通真实供应商、部署模型或取得语义评估成绩。
六表、冻结实验和历史报告保持不变；下一项补齐对抗用例，真实模型评估和人工复标仍待完成。

## 31. 审核合成对抗用例

第二十八次功能提交新增[24条合成挑战与失败分母说明](docs/审核对抗用例.md)。
六类各4条，覆盖指令注入、字符混淆、关键词误拦截、引用语境、长文本与边界输入。
预期由作者编写并附说明，尚无独立人工复标，不作为金标准或真实校园分布准确率。

```powershell
./.venv/Scripts/python.exe scripts/run_moderation_challenges.py
# 仅接受不存在的新目录，不覆盖旧报告：
./.venv/Scripts/python.exe scripts/run_moderation_challenges.py --output-dir runtime/challenge_run_01
```

默认明确使用mock，不受LLM_BACKEND环境变量改为远端；远端必须显式给出--backend和--connect。
每条最多一次，无重试或降级；不发布内容、不读写用户数据库或线上审核状态。
matched、mismatched、契约失败、不可用和运行器异常分别计数，失败仍在总分母中；条件匹配率另列且零完成为null。
报告保留逐条结果、各类分母、用例/实现指纹及Python版本，不包含原始模型输出、证据或密钥地址。

保存的[离线挑战报告](reports/moderation_adversarial_mock_v1/report.md)共有24条完成，14条符合作者预期、10条不符。
不符集中在字符混淆3条、关键词误拦截4条及引用语境3条，未删例或调规则掩盖结果。
命令发现不符时返回1，因此当前基线复现返回1是预期行为；单元测试另行验证运行器是否正确。
这不是线上准确率，也没有运行真实模型或证明抗注入有效；六表及全部旧报告、冻结实验原样保留。

## 32. 审核模型评估协议与工具

第二十九次功能提交新增[评估协议和运行说明](docs/审核模型评估.md)。
prepare复核第6项的源数据、盲标清单和两份独立标注文件，双方必须填全；分歧需另行声明裁决。
未满足门槛时只报告待办，不用旧存储标签或模型结果补齐，也不导出部分参考集或模型指标。
ready才生成带原文与来源指纹的dataset.json；身份、独立性和裁决质量仍需人工负责，指纹不是来源认证。

run默认显式mock；远端需--backend和--connect，会把参考集原文逐条发送到指定服务。
每条一次、无重试或降级，结果保留失败；固定四类混淆矩阵另列no_valid_result，
同时提供全样本/成功条件accuracy、Macro-F1、逐类指标、完成率及误放行/误拦截和未决分母。
记录模型ID和操作者声明版本的指纹，但不声称已冻结或验证远端权重；run报告不存原文、引用或原始模型输出。

当前[待标注状态](reports/moderation_evaluation_pending_v1/report.md)对应100条任务，两人各完成0条，
dataset与metrics均为null。本次完成工具和公式/门槛测试，尚未完成真人复标或真实模型评估。
原数据已被历史实验使用，复标也不能自动变成新的独立最终测试集；仍需新数据与实际实验。
所有导出只用新目录，六表、标注任务、冻结实验与旧报告保持不变；下一项进入缓存设计与命中/失效策略。

## 33. 推荐缓存容量、TTL与统计

第三十次功能提交新增[推荐缓存协议与边界说明](docs/推荐缓存.md)。
默认最多256条、写入后60秒到期；命中更新LRU顺序但不延长TTL，过期项先清理，超量再淘汰最久未使用项。
按用户与k隔离，空结果也缓存；读写均复制嵌套值，返回对象的修改不会污染后续命中。
首次推荐仍须通过解释与响应契约才写缓存，命中继续经过HTTP响应校验。

可用RECOMMEND_CACHE_MAX_ENTRIES（1–4096）和RECOMMEND_CACHE_TTL_SECONDS（大于0且不超过3600秒）配置，
非法配置在启动时报错；.env.example只作模板，不自动加载。
0.5.0的/api/stats保留cache_size，并增加一致的cache快照：命中、未命中、写入、容量淘汰、过期、失效事件及条目数。
只有发布持久化成功或模型替换成功才按原因失效；审核拦截、降级、存储失败和训练失败不清缓存。

受控时钟测试核对到期边界、LRU顺序、拷贝隔离及排名/分数/解释不变，不将其当作线上性能结果。
缓存仅在当前进程有效，条数上限不是字节上限；不支持跨进程即时广播，也未报告P95或加速倍数。
六表、冻结实验与历史报告保持不变；下一项补齐持久化内容版本与缓存失效核对，再做并发和性能对照。

## 34. 持久化内容版本与跨进程缓存核对

第三十一次功能提交新增[内容版本与快照说明](docs/内容版本与缓存失效.md)。
SQLite通过触发器在发布表INSERT、UPDATE、DELETE的同一事务内推进版本，回滚也会撤销版本变化。
旧数据库启动时事务迁移，保留原内容和编号；数据库标识随迁移生成并持久保存，区分版本数字相同的不同数据库。

每次推荐先读数据库版本，再允许缓存命中；未命中则在单一读事务中取得版本与在线内容。
检测变化按content_revision原因失效，不必等待60秒TTL；读库失败返回503，不继续使用旧缓存。
0.5.1的cache新增content_revision，表示缓存最近核对的版本，未绑定时为null；不等同于实时数据库版本。
发布成功仍先落库再清缓存，不在提交后追加可能失败的版本读取，下一次推荐重新绑定版本。

测试覆盖独立进程写库后实际HTTP推荐更新、旧库迁移、增改删/回滚、同快照读取及计算期间提交。
请求只能保证采用核对时或读取快照时可见的内容，核对之后的并发提交可能在下一次请求才可见。
这是请求时核对，没有后台广播，也不覆盖绕过触发器、在线恢复旧备份或内存模型跨进程同步。
六表及历史报告保持不变；下一项完善缓存与发布并发测试，尚未报告P95或加速倍数。

## 35. 推荐、发布与缓存并发验证

第三十二次功能提交补齐[并发场景、锁顺序与验证方法](docs/推荐与发布并发验证.md)。
12项专项用线程事件和屏障控制明确交错，覆盖同键首次计算、用户/k隔离、发布前后读取、回滚、
慢审核、审核失败隔离、模型替换/训练失败、外部提交，以及缓存并行读写与计数守恒。
推荐、发布提交/失效、模型替换仍由同一进程锁串行保护；审核和训练保持在锁外。

另有真实HTTP混合并发：4次成功发布、2次拦截、4次读取，同时核对新内容、版本及失效事件。
测试不假定线程发起顺序等于提交顺序，也不将有限交错通过解释为所有并发情况都已证明正确。
应用行为和0.5.1契约沿用上一项，本次增加回归验证；六表及历史实验报告保持不变。
下一项进行P95性能对照，目前不报告吞吐量、加速倍数或响应时间承诺。

## 36. 推荐缓存路径性能对照

第三十三次功能提交新增[计时协议与复现说明](docs/推荐缓存性能对照.md)，
使用临时空在线库、固定六个用户/k键和当前ItemKNN topk=30，对强制未命中与预热命中交替测量。
当前[独立本机报告](reports/recommendation_cache_performance_v1/report.md)共360条，失败0；
两路径各180条，完整推荐和JSON结果一致，P95分别3.1575ms和1.2166ms。

```powershell
./.venv/Scripts/python.exe scripts/benchmark_recommendation.py --output-dir runtime/performance_run_02
```

测量边界是实际推荐函数、响应Schema校验与JSON序列化，不包含HTTP/浏览器、并发负载或审核。
JSON保存原始纳秒、分解阶段、每键分母、缓存/评分调用核对及输入/实现指纹；P95按nearest-rank计算。
任一样本失败、结果不一致或路径不符均不展示成功子集汇总，输出只使用全新目录。
本次没有比较历史代码或宣称线上加速、吞吐量、统计显著性；六表、旧报告和应用契约保留。
下一项进入页面交互、可解释性展示及异常反馈。

## 37. 页面请求状态与发布反馈

第三十四次功能提交新增[交互规则与验证说明](docs/页面请求状态与反馈.md)。
发布期间防重复点击，失败/拦截/离线参考保留正文；成功时不会清除等待期间编辑的新草稿。
已发布后的列表刷新失败单独提示，各区可重试GET，不把“已发布”改成“发布失败”，也不自动重发POST。
推荐、登录、统计与记录忽略过时响应，切换用户或条数不会被旧结果覆盖。

新增多行正文、就地加载/错误/空状态、输入提示及基础语义标签，保留原有转义和审核引用高亮。
客户端超时不代表服务端取消；输入只保留在当前页面，防重复不等同于跨标签/服务端幂等。
15个前端状态场景及实际HTTP/接口回归验证这些边界；浏览器目测因访问权限检查中止，未记为通过。
后端仍为0.5.1，六表与历史报告保持不变；下一项完善推荐解释明细展示。

## 38. 推荐评分依据明细

第三十五次功能提交新增[字段对应与展示边界](docs/推荐解释明细展示.md)。
卡片可展开实际历史来源、交互值×保留相似度、最多3项贡献、未展示贡献合计、原始/重建分数及带符号残差。
分别说明有依据、无历史、无正贡献和新内容；缺失或不一致的解释标为明细不可用，不补造来源。
明细6位有效数字并保留接口原值提示，说明分数不是喜好概率；页面不改变推荐排序或模型。

11个展示场景、16个请求状态场景与原有安全回归通过；真实3,079条基线推荐、缓存返回和新内容经同一组件核对。
HTTP验证静态组件可加载，后端仍为0.5.1；未把Node测试当作真实浏览器视觉/读屏验收。
六表与历史报告保持不变，下一项处理页面可访问性与异常流程验收。

## 39. 页面可访问性与异常流程验证

第三十六次功能提交补齐[实现、自动化边界与待验清单](docs/页面可访问性与验收.md)。
新增窄屏网格/控件规则、独立审核表滚动区、跳转链接、表单与标题语义、字段错误关联及首错聚焦。
评分原值可展开阅读，不再只能悬停；后台刷新不主动聚焦字段，定时统计关闭读屏实时播报标记。
20项状态场景、12项解释展示场景及7项静态检查通过，全量585项Python回归通过，原发布/引用转义安全回归保留。

浏览器入口仍返回不可用，因此真实窄屏、原生键盘、缩放与读屏验收均保留为待验，不宣称完整无障碍达标。
后端、六表和历史报告保持不变；下一项进行全量复现审查，真实模型和人工复标工作仍待完成。

## 40. 独立复现审查入口

第三十七次功能提交新增[复现审查与交付边界](docs/复现审查与交付边界.md)。
28组材料有生产入口、相关测试与明确范围；教师参考、历史结果、PNG和性能样本不冒称已重新生成。
默认只生成清单，显式--run-tests才运行5项固定检查，并核对受保护文件前后字节一致。
结果只写全新目录，缺失、失败和跳过不被隐藏；16项工具专项测试通过。

本次实际审查记录见[独立记录](reports/reproduction_audit_v1/report.md)。
固定5项检查全部通过：601项Python测试无跳过，3组Node及数据质量比对通过，188个受保护文件前后字节一致。
真实模型、人工复标、浏览器验收、新最终留出及生产安全仍未完成，审查不签发交付批准。

## 41. 报告与答辩文字素材

第三十八次功能提交整理报告正文、证据索引、答辩提纲、隔离库视频脚本和真实贡献待填表。
[数字核对表](docs/报告数字核对表.json)中的34项保存值核对通过，4篇新文档的80个本地链接有效；
数据质量检查与真实推荐到Node组件的两项短复现命令实际通过，没有重跑全量训练回归或覆盖旧报告。

任务书缺项单独列明：同口径SocialMF冷启动复核、独立批处理/部署性能、真实模型与真人标签、
浏览器人工验收及双人协作证据仍不能记为完成。未虚构成员身份、贡献比例、视频或最终文件。
下一项进行最终运行/备份与交付交接，依赖真实成员或外部实验的事项仍须如实保留。

## 42. 运行、备份恢复与交付交接

第三十九次增量提交新增[SQLite发布库工具](scripts/publication_backup.py)与[交接说明](docs/最终运行与交付说明.md)。
inspect只读检查，backup/restore使用SQLite快照且只输出全新文件；核对正文全列、结构、编号序列与内容版本。
16项专项测试覆盖WAL、未提交排除、复制期间提交、编号/触发器延续、拒绝覆盖和真实命令链路。
本次测试只操作临时库，不改动现有运行库；全量审查另存[新记录](reports/reproduction_audit_v2/report.md)，保留v1。
最终5项检查全部通过：617项Python测试无跳过、3组Node及数据质量比对通过，193个受保护文件前后字节一致。

阶段计划累计40次（含基线）不等于课程完成：真实双人贡献、模型与标签实验、缺项性能/冷启动实验、
浏览器验收、最终PDF/PPT和视频仍按交接清单保留为未完成，不能仅凭提交数量宣称通过。
