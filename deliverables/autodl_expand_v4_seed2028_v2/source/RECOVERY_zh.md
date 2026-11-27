# v4 seed 2028 v2 运行与恢复

使用同目录 [README_zh.md](README_zh.md) 中的 v2 命令。首次启动仅传根目录：

```bash
bash "$PKG/launch_expanded.sh" /root/autodl-tmp
```

v2 按包内 `runtime_contract.json` 直接核验当前环境，无需旧 A/B 运行目录或结果。当前模型与 native20 原始前缀仍须保留且通过身份核验，可通过 `INFTY_MODEL_DIR` 和 `INFTY_BASELINE_DIR` 指定实际位置。

此前首版因旧环境元数据缺失而失败，未产生动作分支，不作为恢复源。每次首次启动或恢复均新建 `infty_expand_v4_seed2028_v2_XXXXXXXX` 目录，不覆盖来源。

只有相同 v2 代码、计划、权重及信号身份的已停止运行，且已通过五题数值审计，才可恢复：

```bash
bash "$PKG/launch_expanded.sh" /root/autodl-tmp "$RUN"
```

这里的第二个参数是本版中断运行目录，不是旧环境目录。完整分支验证后复用，未完成分支从原前缀重跑，最终为 seed 2028 的 30 条唯一分支。单 seed 首版、旧双 seed v4、旧 v3 及其结果均不作为本轮恢复源。归档、补打包与状态命令详见 README。

旧 `run_paired.sh` 等文件仅保留用于冻结核心兼容测试，不是本轮执行入口。本次代码交付不启动实验。
