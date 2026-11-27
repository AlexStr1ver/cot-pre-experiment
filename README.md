# cot-pre-experiment

继续“attention 熵变化 H＋短答案置信度 C，免训练选择摘要／重置时机”的原始方向；模型保持冻结，不默认转为训练探针或跨层判别器，不覆盖旧结果。历史背景见 [README_HANDOFF_zh.md](cot/README_HANDOFF_zh.md)。

当前已有少量同前缀实验用于观察摘要的局部收益和风险；正式 A/B/C 选择器尚未实现或验证，C 仍是旁路短答案试探，token 概率不是校准后的答案正确概率。

当前独立交付为 **v4 seed 2028 v2**：五题 **[10,11,12,15,19]** × 三个前缀位置 = **15 个前缀**；每点仅运行 seed **2028** 的 A/B，共 **30 条分支**。保留 H/C 采集、数值检查、预算与中断恢复。科学计划与单 seed 首版一致。v2 修复缺失旧 A/B 运行目录元数据导致的启动失败，使用包内运行契约直接核验当前环境；只需保留当前模型和 native20 原始前缀，旧 A/B 结果不再是启动依赖。旧代码包和已有结果不变。

- [单 seed 2028 v2 执行说明](deliverables/autodl_expand_v4_seed2028_v2/README_zh.md)
- [下载单 seed 2028 v2 代码包](deliverables/autodl_expand_v4_seed2028_v2/autodl_expand_v4_seed2028_v2.zip)
- [固定计划与任务范围](deliverables/autodl_expand_v4_seed2028_v2/source/expansion_plan.json)
- [探索性分析计划](deliverables/autodl_expand_v4_seed2028_v2/source/PREREGISTRATION_zh.md)
- [本地检查记录与验证边界](deliverables/autodl_expand_v4_seed2028_v2/VALIDATION.json)
- [保留的单 seed 首版](deliverables/autodl_expand_v4_seed2028/README_zh.md)
- [保留的旧双 seed v4](deliverables/autodl_expand_v4/README_zh.md)

本次交付仅修改、检查并发布代码与文档，不执行模型推理或 AutoDL 实验。执行说明中的 AutoDL 命令留待用户之后运行。
