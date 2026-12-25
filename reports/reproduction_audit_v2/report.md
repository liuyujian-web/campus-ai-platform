# 项目复现审查记录

状态：`passed`；回归验证：True；交付批准：False。

状态通过只表示本次固定检查通过，不表示全部实验或人工验收完成。

| 检查 | 状态 | Python测试数 |
|---|---|---|
| data_quality | passed | None |
| python_suite | passed | 617 |
| frontend_security | passed | None |
| frontend_states | passed | None |
| recommendation_view | passed | None |

受保护输入文件数：193；前后字节一致：True。

完整SHA-256清单、每项退出码和未映射/缺失文件见JSON；不保存子进程原始输出或环境密钥。

| 报告组 | 生产入口（仅索引，不自动执行） | 范围 |
|---|---|---|
| data_quality | scripts/check_data.py | regression_covered_not_individual_execution_attestation |
| noise | scripts/analyze_noise.py | regression_covered_not_individual_execution_attestation |
| annotations | scripts/annotations.py | pending_human_annotations |
| context | scripts/analyze_context.py | regression_covered_not_individual_execution_attestation |
| text_features | scripts/analyze_text_features.py | regression_covered_not_individual_execution_attestation |
| text_split | scripts/analyze_text_split.py | regression_covered_not_individual_execution_attestation |
| grouped_classification | ml/train.py | regression_covered_not_individual_execution_attestation |
| logreg | scripts/analyze_logreg.py | regression_covered_not_individual_execution_attestation |
| logreg_history | scripts/record_logreg_training.py | regression_covered_not_individual_execution_attestation |
| classification_grid | scripts/run_classification_grid.py | regression_covered_not_individual_execution_attestation |
| classification_comparison | scripts/compare_classifiers.py | regression_covered_not_individual_execution_attestation |
| cluster_initialization | scripts/analyze_cluster_initialization.py | regression_covered_not_individual_execution_attestation |
| cluster_empty | scripts/analyze_cluster_empty.py | regression_covered_not_individual_execution_attestation |
| cluster_grid | scripts/run_cluster_grid.py | regression_covered_not_individual_execution_attestation |
| cluster_profiles | scripts/analyze_cluster_profiles.py | regression_covered_not_individual_execution_attestation |
| mf | scripts/analyze_mf.py | regression_covered_not_individual_execution_attestation |
| social_mf | scripts/analyze_social_mf.py | regression_covered_not_individual_execution_attestation |
| recommendation_evaluation | scripts/evaluate_recommendations.py | regression_covered_not_individual_execution_attestation |
| recommendation_grid | scripts/run_recommendation_grid.py | regression_covered_not_individual_execution_attestation |
| recommendation_ablation | scripts/analyze_recommendation_ablation.py | regression_covered_not_individual_execution_attestation |
| recommendation_explanations | scripts/analyze_recommendation_explanations.py | regression_covered_not_individual_execution_attestation |
| moderation_challenges | scripts/run_moderation_challenges.py | mock_challenges_not_real_model_quality |
| moderation_reference | scripts/evaluate_moderation.py | pending_reference_not_model_metrics |
| cache_performance | scripts/benchmark_recommendation.py | saved_samples_checked_not_new_timing_reproduction |
| logreg_plot | scripts/plot_logreg_training.py | plot_regression_not_pixel_equality |
| cluster_plot | scripts/plot_cluster_grid.py | plot_regression_not_pixel_equality |
| historical | scripts/run_all.sh | preserve_only_do_not_rerun_over_current_reports |
| teacher_reference | 教师基线导入，无当前复现入口 | imported_baseline_preserve_only_no_current_reproduction_entry |

## 限制

- Catalog links are declared coverage, not individual artifact execution attestations.
- Historical reports and PNG pixels are not regenerated; saved P95 is not rerun or promised.
- Mock and loopback tests do not evaluate a real model, human annotations, or browser accessibility.
- No production authentication, deployment acceptance, or new final holdout is approved.
- Hashes detect local byte changes; they do not authenticate provenance or prevent transient changes.
- Only listed input trees/configs are compared; runtime databases, docs and Git metadata are excluded.
