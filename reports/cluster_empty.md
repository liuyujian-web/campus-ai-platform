# K-Means 空簇与重复点诊断

协议：kmeans_empty_cluster_diagnostic_v1；固定 seed=42、random 初始化。

合成小样例仅作算法回归，不替换六张项目 CSV；每个样例的 k 和更新预算预先固定。

| 样例 | 策略 | SSE | 实际簇数 / k | 恢复次数 | 更新次数 | 分配稳定 |
|---|---|---|---|---|---|---|
| recoverable_duplicate_seeds | keep | 50.000000 | 2 / 3 | 0 | 1 | True |
| recoverable_duplicate_seeds | farthest | 0.000000 | 3 / 3 | 1 | 2 | True |
| identical_rows | keep | 0.000000 | 1 / 3 | 0 | 1 | True |
| identical_rows | farthest | 0.000000 | 1 / 3 | 0 | 1 | True |
| fewer_distinct_rows_than_k | keep | 0.000000 | 2 / 4 | 0 | 1 | True |
| fewer_distinct_rows_than_k | farthest | 0.000000 | 2 / 4 | 0 | 1 | True |
| one_update_budget | keep | 50.000000 | 2 / 3 | 0 | 1 | True |
| one_update_budget | farthest | 25.000000 | 3 / 3 | 1 | 1 | False |
| project_all_interactions | keep | 205.130228 | 2 / 2 | 0 | 3 | True |
| project_all_interactions | farthest | 205.130228 | 2 / 2 | 0 | 3 | True |

## 恢复和停止规则

先更新非空簇均值，再按空簇编号依次恢复。每次选取到有效均值及本轮已恢复质心的最小平方距离最大的样本；并列取原始行序首项。补入后更新剩余距离，不重复抢同一正残差点。不强行搬移标签，不从单点簇夺走样本，也不扰动重复值。keep 为旧策略对照。

最大残差为零时停止本轮恢复，记录 no_positive_squared_distance。不同坐标少于 k 时，按首质心处理并列的最近分配不能得到 k 个非空簇；报告保留请求 k、不同坐标数、实际簇数和未占用质心编号。

每次完整的均值更新/恢复后重新分配；分配不变才记 converged=True。该标记仅表示分配稳定，不保证 k 个非空簇或全局最优。预算耗尽且分配仍变化时记 iteration_limit；标签始终对应返回质心的最近分配，SSE 与之匹配，此时质心未必是最终分组均值。

JSON 保留全部小样例、标签、质心、未舍入 SSE、恢复行索引（从 0 开始）、恢复前平方距离及停止原因。未修改输入、未做随机重试或种子选择。

项目数据对照使用全量 320×60 二值交互行归一化特征；仅作固定 k=2 的描述性检查，不是留出性能，也不证明恢复策略在一般数据上更优。旧初始化报告及所有历史报告保持原样；多种子、k 搜索、轮廓系数校验和分群解释仍待完成。
