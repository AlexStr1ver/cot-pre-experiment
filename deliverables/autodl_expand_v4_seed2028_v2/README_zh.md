# v4 单 seed 2028 v2：独立环境核验，15 个前缀、30 条 A/B 分支

本包是单 seed 2028 交付的独立 v2 工程修复版，修复启动流程依赖旧 A/B 运行目录中环境元数据的问题。原单 seed 包在旧目录已删除时会在环境准备阶段失败；本版将运行契约随包提供，并直接核验当前环境，无需旧 A/B 结果或旧运行元数据。科学计划不变：仍只运行 seed 2028、五题、15 个前缀和 30 条 A/B 分支。模型保持冻结，不训练、不更新权重。正式 ABC 选择器尚未实现或验证，C 仍是旁路短答案试探。

原代码来自 `codex/autodl-signal-delivery` 分支提交 `b1543fe5d551d34685ce458e9774ecfc0c8cec58` 的 `deliverables/autodl_expand_v4/source`。原双 seed v4、单 seed 首版代码包及已有结果均保留原样；本版目录、ZIP、运行目录和恢复身份独立。发布分支为 `codex-seed-2028`，原 `codex/autodl-signal-delivery` 分支保留不变。

## 固定范围

- 五道开发题固定为 **[10,11,12,15,19]**，即旧 native20 中三个目标均可用且不属于旧 H/C 配对三题 [1,6,8] 的全部剩余题，不按答案或收益挑题。
- 三个目标为 **1024、2048、4096**，各取之后 128 token 内首个段落边界，共 **15 个前缀**，沿用原前缀 token ID 和 hash。
- 每个前缀只使用 **seed 2028**，分别执行 A 原上下文继续与 B 立即摘要重置后继续，共 **15 对、30 条分支**。不调度其他动作 seed。
- 15 点全部采集 raw/normalized attention H、相对最早点的变化、短答案 C、完整 probe 输出及成本。C 是生成 token 概率线索，不是校准后的答案正确概率；不增加独立的 C 动作分支，也不以 C 自动早停。
- 原 `actions.py`、`decoder.py`、`collect_phase2.py`、`v1_core.py`、`prepare_plan.py` 保持原字节；FP32、关闭 TF32、temperature 0.7、top_p 0.95、摘要 cap 1024、共享前缀计入 16384 总生成预算、失败扣费回退规则不变。
- 旧 54 条配对结果和旧双 seed v4 数据均不重跑、不覆盖、不混入新结果。新旧集合分别按题报告；30 条分支不是 30 道独立题。
- 本轮仍是此前探索过的 native20 开发题，test120 继续封存。

固定计划见 [expansion_plan.json](source/expansion_plan.json)，分析边界见 [PREREGISTRATION_zh.md](source/PREREGISTRATION_zh.md)。不因中途答错、摘要失败或收益不佳删除状态、换题或重复赢家。单 seed 结果只能发现待验证候选，不能证明跨 seed 稳定性。

## 下载、上传和启动

下载 [autodl_expand_v4_seed2028_v2.zip](autodl_expand_v4_seed2028_v2.zip)（GitHub 文件页点击 **Download raw file**），上传到 `/root/autodl-tmp/`。以下命令供用户之后在 AutoDL 执行，会启动真实 H/C 采集和 A/B 推理；本次代码交付没有执行这些命令。

```bash
UPLOAD_DIR=$(mktemp -d /root/autodl-tmp/infty_expand_v4_seed2028_v2_package_XXXXXXXX)
unzip -q /root/autodl-tmp/autodl_expand_v4_seed2028_v2.zip -d "$UPLOAD_DIR"
PKG="$UPLOAD_DIR/autodl_expand_v4_seed2028_v2"

bash "$PKG/launch_expanded.sh" /root/autodl-tmp
```

只需根目录参数；不要再传入旧 A/B 运行目录。模型与 native20 原始前缀仍使用下面的当前输入路径，旧 A/B 结果目录不需要恢复。启动器每次创建新的 `infty_expand_v4_seed2028_v2_XXXXXXXX` 目录并后台执行；不要重复启动，实例须保持开机。

执行顺序：包校验 → 按包内 `runtime_contract.json` 直接核验当前环境和隔离导入 → CPU 测试 → 权重 SHA 与 15 个前缀核验 → 15 点 H/C 采集及 collector 数值检查 → 封存信号 → 五题最长前缀数值审计 → 全部 30 条 A/B。

包内契约核验 Python 3.10、PyTorch 2.6（CUDA 12.4）、Transformers 4.51.3 及 RTX 4090 D 等原数值运行条件。优先复用通过核验的当前环境，依赖异常时才按恢复逻辑新建环境，不覆盖原环境。工程检查失败时停止；摘要失败、答错或预算截断按原协议保留并继续。

默认输入路径：

- 模型：`/root/autodl-tmp/inftythink_day1/models/InftyThink-1.5B`
- 原始 native20 基线：`/root/autodl-tmp/inftythink_official_check/outputs/native5`。目录名虽为 `native5`，本计划要求其中保留原来的 20 条 native20 记录、原始 token ID 和运行配置；它不是旧 A/B 实验结果目录。

若当前输入已移动，可显式覆盖路径后启动：

```bash
INFTY_MODEL_DIR=/实际模型目录 \
INFTY_BASELINE_DIR=/实际native20基线目录 \
bash "$PKG/launch_expanded.sh" /root/autodl-tmp
```

覆盖路径不会放宽身份检查：模型文件、原始基线记录和 15 个前缀仍须匹配冻结的 hash。不允许把新采样或改写后的轨迹当作原始前缀。

## 状态与完成条件

启动器会打印实际运行目录、日志、状态命令和回传 ZIP 路径。也可替换下面的 RUN：

```bash
RUN=/root/autodl-tmp/infty_expand_v4_seed2028_v2_本次实际后缀
python3 -I "$PKG/isolated_expand_entry.py" script status_expanded.py "$RUN"
```

首次完整运行应满足：

```text
exit_status.txt = 0
evidence/signals/summary.json: completed=true, executed_positions=15, canary_passed=true
results/summary.json: mode=expand, completed=true, completed_branches=30
results/summary.json: new_branches=30, reused_branches=0, numerical_audit_passed=true
```

预算截断属于完成的实验记录，不代表得到了有效答案；最终正确性需人工复核。分数或表达式答案的自动整数评分可能为 null，不能自动判错，也不能当作程序故障。

30 条动作分支全部用满预算时，最多追加生成 **418700 token**，计算为 `2 × Σ(16384 − cut)`，其中求和遍历固定 15 个前缀，包含 B 分支的摘要生成预算。这个数不含旁路答案试探、数值审计和监测成本；这些成本必须单独报告，且完整推理成本还需计入共享前缀。减少动作 seed 不会减少 15 点 H/C 采集和五题数值审计的固定工作，不能据此宣称总墙钟时间减半。

结束或报错后，回传本次新的 `/root/autodl-tmp/infty_expand_v4_seed2028_v2_XXXXXXXX_return.zip`，不重复上传旧实验目录。

## 中断恢复

此前单 seed 首版因缺少旧运行元数据在环境准备阶段失败，没有产生可恢复的动作分支。请用上面的 v2 首次启动命令创建新运行，不把该失败目录传作恢复源；原失败包仍保留供诊断。

若本版失败发生在环境、信号采集或数值审计阶段，尚无可复用的完整动作分支，重新执行首次启动命令并回传失败包即可，来源目录保留。

只有本版已通过五题数值审计并产生完整分支时，才从停止后的本版目录恢复：

```bash
bash "$PKG/launch_expanded.sh" /root/autodl-tmp "$RUN"
```

恢复命令的第二个参数是已停止的本版运行目录，不能再填写旧环境目录。恢复仅接受同版 **v4 seed 2028 v2**：原 15 点信号与 manifest 逐字节复制；当前权重、前缀、代码和计划身份重新核验；完整分支逐条验证 hash 后复用，未完成分支从原前缀重跑；五题数值审计仍重做。不支持 token/KV 级续跑，不接受单 seed 首版、旧双 seed v4 或旧 v3 结果。恢复会创建新目录，最终唯一分支数仍为 30，`new_branches + reused_branches = 30`。

普通终止自动归档。关机或 SIGKILL 后，确认相关进程均停止，可在状态命令末尾加 `--pack` 补打包，不覆盖原 ZIP。

## 本次验证与研究边界

本次只交付代码、文档和本地代码检查；没有执行模型推理、模型训练或 AutoDL 实验。实际通过的检查及未执行项以 [VALIDATION.json](VALIDATION.json) 为准，旧版真实 tokenizer／前缀核验不冒充本版的新验证。AutoDL 上的依赖、完整权重、数值和资源检查仍需运行时通过。

研究目标是识别 C 尚不能可靠作答时，B 相对 A 是否存在条件收益，以及 H+C 能否在长度、随机、H-only、C-only 等规则之外提供选择价值。当前 C 每状态只做一次短答案旁路诊断，其成本包括独立 prefill 和生成。正式 A/B/C 在线选择器、可靠早停规则及包含监测、试探、摘要、重置后计算的质量—总成本比较留到下一阶段，不能以这批离线分支直接宣称端到端加速或联合信号已有效。

代码包和逐文件校验值见 [SHA256SUMS](SHA256SUMS)；包内 `checksums.sha256` 由启动器首先核验。
