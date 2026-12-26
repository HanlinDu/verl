# drv1 维护者整备契约与交付状态

本文件描述维护分支的设计约定，不是 `v1` 已通过验收的声明。

## 来源与集成边界

- 基线：`origin/v1 = 257885afe7c8cbe73a45578c2f9ce454ec7651ed`。建立工作树前已重新 fetch。
- #9：`b5a7e30ad3453b7ac966ffa50603743ecb455789`。十个来源提交完整保留在维护分支祖先链中。
- #5：`c09a59c428c4879a584c85451f38a4db985ef488`。错误文本、best-effort 日志、中断传播和阶段记录按该来源适配到 #9；没有覆盖整份 trainer，没有声称 #5 的旧 GPU 记录验收了本分支。
- #3：`e374a391831bc064a5aa95d58e98b78287aca22c` 的工具已在本地适配；说明见 `DRV1_INTEGRATION.md`。本轮没有更新远端该 PR、修改分支保护或发布 acceptance 状态。
- #6、自动策略和多机不属于本批必须完成的功能。旧多机分支与旧现场保持原样。

来源 #9 的 tip 与后续维护提交必须区分；本地提交也不自动成为已冻结候选。
历史未提交诊断必须用运行清单中的源码哈希识别，不能把当时的 HEAD SHA 当作修复的身份。
正式验收则绑定真实 PR 的 base/head/merge tree，不把历史诊断回填为候选结果。

## 设计约定

1. 首批融合依赖 dynamic resize、shared pool 和 hard-switch 同时开启。构造 trainer 与进入 fit 时检查冲突；续训拒绝首批融合。首批必须完整，实际初始布局仍须为 2/6，恢复为 4/4 后才训练。
2. `weight_version` 表示成功的 actor 更新次数。trainer step、batch ID、sync ID、group generation 不可代替它。新格式续训读取保存时的实际 actor 更新数，并在 `fit_begin.actor_updates_before` 明确记录；旧普通路径保留按已恢复步数扣除 critic-only warmup 的兼容逻辑。修改 warmup 配方后续训不在本批验收范围内，新格式会拒绝该变更。
3. managed/ordinary 同步都记录同一组真实 prepare、transfer、finalize、KV 边界。一次同步只有一个关联 ID。`teardown_group` 是 finalize 调用边界，不等价于 native communicator 销毁；后者依赖生命周期证据。
4. 留批成功提前切换明确发出 `sync_replaced_by_resize`。分析器必须核对 accepted proposal、当前消费批、成功 scheduled switch、其中恰好一次传输和实际的更新前权重版本。缺事件、重复发布、错版本或 rejected/hold 都不能冒充替代同步。
5. GPU-direct 失败必须终止，不回退 disk，不报告切换成功。保留批次只消费一次，最后一步不多发一批；样本、mask、log-prob、UID 在重分区后保持对应。
6. 普通 resize 诊断是 best-effort；业务异常与 KeyboardInterrupt/SystemExit 原样传播。清理失败单独记录并附注于原始异常。严格统一 trace 与权重观测写失败仍是验收失败，不应用普通诊断的吞错策略。

### 启动 rendezvous 的所有权

hybrid shared-pool 必须先启动 rollout 副本，让 vLLM 在训练模型分配之前评估可用显存。
不能因此把一个“探测为空闲、随后关闭 socket”的端口地址悬空留给后续训练初始化：
延迟期间其他 socket 可以占用它，导致训练 TCPStore 报 `EADDRINUSE`。

该路径由 CPU-only Ray actor 在 `port=0` 上创建真实 TCPStore，持有监听后才发布地址。
训练 rank（包括 rank zero）全部作为客户端连接，不再次竞争绑定同一端口。
所有者由控制侧视图和实际 physical worker 同时持有；spawn、fused 和 subgroup
视图不会提前释放它。构造失败会尝试清理本次已创建的 worker 与 store owner，
清理异常不能覆盖原始异常或中断。正常生命周期结束后，物理 worker 不再持有 store，
其监听端口才能释放。

模式仅在 `dynamic_resize_shared_pool_enabled(config) && hybrid_engine` 时自动启用。
关闭 resize 的普通路径保持原初始化方式；不增加权重发布或 GPU 同步，也不重排上述显存预算顺序。
该模式拒绝手工 master 地址/端口、端口范围、detached worker 和冲突的 `DIST_INIT_METHOD`。
`VERL_RAY_EXTERNAL_STORE` 是受保护的内部信号，不是用户用来指向任意外部服务的开关。
它不改变 vLLM 独立创建的 rendezvous。

同一物理组重新初始化默认 process group 时使用独立的 store 前缀，避免复用旧 rendezvous key。
初始化 generation、权重同步 group generation、`weight_version`、batch ID 仍是不同标识。
失败初始化不通过自动重试或换一个随机端口伪装成成功；必须保留失败并重新建立一致的组生命周期。

### 续训与更新指标证据

`actor_update_end` 在开启统一 trace 时记录已经返回的 actor loss、grad norm 和学习率标量，
不增加 actor RPC；结束时间仍取 actor 调用刚返回的边界。验收读取该持久记录，
不依赖可能在 Ray 退出时丢失末行的控制台转发。

同布局 FSDP2 续训可显式设置 `VERL_CHECKPOINT_VERIFY=1` 与绝对路径
`VERL_CHECKPOINT_VERIFY_DIR`。默认关闭，不增加普通加载开销。开启时要求完整的
model/optimizer/extra 同 rank/world-size 分片：先冻结输入状态的完整本地值签名，再加载并对照
model、optimizer、scheduler、RNG 的实际状态，拒绝非有限或不能可靠比较的值。
DTensor 只读取本地分片及布局，不解析旧 checkpoint 的通信组句柄。
每个 rank 单独写入验证记录；必须结合所有 rank 的记录、原始 checkpoint 文件身份和续训结果核对，
不能将一份局部记录当作整个训练或跨布局 checkpoint 已验收。

### 已消费的数据边界

one-step 流水线可能在训练第 N 批时，已经读取并生成第 N+1 批。
不能在保存第 N 步时直接使用已经推进的 loader 游标，否则续训会跳过尚未训练的数据。
新格式在读取每批后保存独立的 loader 状态快照，在该批被 trainer 接收时确定
`global_step` / epoch；checkpoint 写入这个已消费边界，而不是正在预取的活游标。
快照元数据在发往 actor 前移除，不随 rollout/actor RPC 传输。

`data.pt` 仍保存原始 TorchData state_dict，额外的 `drv1-dataloader.json` 记录
已消费步数、epoch、每 epoch 批数、batch size、loader worker 数、
实际 actor 更新数、warmup、数据文件摘要与最后输入指纹。
该记录写完后才允许更新 `latest_checkpointed_iteration.txt`。
加载核对字段和文件摘要；跨 epoch 也恢复 sampler 状态，不以整除步数为由丢弃它。
已经达到训练目标的新格式续训不会再生成、训练或发布一次额外更新。

批次输入指纹覆盖实际 CPU prompt tensor 的字段名、dtype、shape 和完整字节，
不记录 token 内容，也不增加 GPU 同步。保存/加载/消费事件写入原生 trace，
供 checkpoint 专项验证比较控制运行与恢复运行的后续提示批次顺序。
它不是生成轨迹指纹，也不是完整 DataProto 的逐字段证明。

**未消费的预取 rollout 不存入 checkpoint。** 续训从已消费输入边界重新生成这些提示，
使用恢复后的 actor 权重；不承诺与不中断运行得到逐 token 相同的随机响应或完全相同的优化轨迹。
已消费训练批次不会因此重复，未训练提示不会静默丢失。
actor/optimizer/scheduler/RNG 的加载核对仍由前述严格 FSDP2 验证负责。

冷启动时仅在 dynamic resize 开启且周期 checkpoint 启用时收集 loader 快照；
新格式续训会继续保留该边界。普通关闭 resize 的旧 checkpoint 路径保持原行为。
dynamic-resize 续训遇到未标记的旧 `data.pt` 会明确失败，不能假定它未包含预取进度。
必须在新候选上创建新的 checkpoint；不自动改写或迁移原有 checkpoint。
这些新增规则仍需目标 Linux/GPU 重验，旧的“最后一步保存后再恢复”诊断不覆盖周期保存时的预取风险。

### 受控故障诊断

`DRV1_RESIZE_FAULT_JSON` 是显式的 precheck 故障探针，普通运行必须清除它。
未设置时不查询进程组、不写文件；设置时必须给出 schema=1、scope、32 位 run ID、
目标 rank、精确 old/new ranks 和绝对 record_dir。探针在现有组内 precheck 共识之前、
目标 runtime 构建之前，先写真实注入回执再抛出带唯一标记的 RuntimeError。
候选模式只允许绑定同一 run 的 failure-cleanup case；诊断模式不能混入候选绑定。
缺回执、错误拓扑、普通失败或训练超时都不能冒充受控故障通过。

worker 回滚同时处理业务异常与中断；回滚或诊断日志再次失败时保留原异常并附注。
正式故障验收仍必须核对原错误传播、未宣告新布局、没有后续成功权重发布和进程/显存清理。

## 状态所有权

| 状态 | 所有者 | 切换规则 |
| --- | --- | --- |
| 完整 rollout batch、消费步和分区 | one-step trainer | 消费一次，按真正训练它的布局分区 |
| loader 游标、epoch 与采样顺序 | one-step trainer / StatefulDataLoader | 新 checkpoint 固定已消费批次边界；未消费预取在续训后重生成，不跳过 |
| actor/critic、optimizer、scheduler | training workers / engines | GPU-direct 搬移或显式 checkpoint handoff；失败不能提交新布局 |
| 生成引擎副本及休眠资源 | hybrid rollout runtime | 与 agent-loop worker 复用不同 |
| 发题 worker、负载均衡与路由 | agent-loop manager | `agent.reuse_on_resize` 仅在对象与成员有效时保留 |
| 权重同步组与成员 incarnation | checkpoint manager / backend | 成员变化先 close；healthy 且成员不变才可复用 |
| 临时首批 checkpoint | one-step trainer | 不更新 resume 指针，成功或失败均清理，清理失败不能覆盖业务失败 |

### 架构与发布边界

下图描述本批 hybrid / GPU-direct 主路径的所有权，不表示所有开关组合已验收。
实线是数据或结果流，虚线是控制关系；权重和重分片张量不经 trainer/manager 的 Python 进程中转。
“旧/新成员”是训练 rank 集合的变化，不表示所有 worker 都被销毁重建。

```mermaid
flowchart LR
    Driver["one-step trainer<br/>batch 消费 / layout 提交 / actor 更新计数"]
    Batch["完整 rollout batch<br/>已消费 loader 边界"]
    Agent["agent-loop manager / workers<br/>发题、路由与收齐"]
    Rollout["hybrid rollout runtime<br/>生成副本与休眠资源"]
    Training["TrainingWorker / engines<br/>actor、critic、optimizer、scheduler"]
    Sync["CheckpointEngineManager / backend<br/>同步组、成员与 incarnation"]
    Checkpoint["checkpoint 文件<br/>训练状态与已消费数据标记"]
    Driver -.->|"调度"| Agent
    Agent -->|"请求"| Rollout
    Rollout -->|"生成结果"| Agent
    Agent -->|"responses / log-probs"| Batch
    Driver -.->|"所有权与消费边界"| Batch
    Batch -->|"按生效布局分区，只消费一次"| Training
    Training -->|"更新完成与指标"| Driver
    Driver -.->|"sync_id / weight_version"| Sync
    Sync -.->|"prepare / transfer / finalize"| Training
    Sync -.->|"接收、应用与 KV 边界"| Rollout
    Training -->|"权重传输"| Rollout
    Driver -.->|"切换控制"| Training
    Training -->|"GPU-direct：旧成员到新成员的状态重分片"| Training
    Training <-->|"训练侧状态保存 / 恢复"| Checkpoint
    Driver <-->|"已消费 data.pt / marker"| Checkpoint
```

- agent-loop worker、生成引擎副本和同步组是三种不同资源；保留其中一种不能证明另外两种被复用。
- trainer 只在 actor 更新实际返回后推进更新计数。同步组 generation、batch ID 和 trainer step
  仍是独立标识；managed finalize 不必等于 communicator destroy。
- 留批提前切换必须用实际替代同步事件说明发布归属；rejected/hold 回普通同步，
  不能通过漏记阶段或重复发布来“完成”边界。
- 新布局只有成功边界才可宣告生效。失败停止后续训练/发题，保留原始异常并尝试清理；
  这不是承诺自动回滚到仍可继续运行的旧布局。
- checkpoint 只固定已消费边界；未消费响应在续训后重新生成。训练状态加载核对不证明
  rollout 随机响应或后续优化轨迹逐位相同。

## 可复现 CPU 契约入口

完整入口要求 Linux `/proc` boot ID 和可验证的单调时钟域。存在 time namespace 接口时记录真实 namespace inode；Linux 5.6 以前的内核只有在 procfs kernel release 与 `uname` 一致、其他 namespace 接口完整且不存在 time/time_for_children/timens_offsets 时，才记录显式 `linux-global-pre-5.6:<release>` 身份。现代或未知内核缺接口、权限错误、回移植接口不一致均失败；分析器仍逐事件核对 boot ID、时钟域和 run ID，不把缺失信息写成通用 unknown。使用 Python 3.12 与 uv 0.9.5 创建独立环境：

```bash
uv venv --python 3.12 .venv
uv pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -r scripts/drv1/requirements-contracts.txt
bash scripts/drv1/check_contracts.sh /tmp/drv1-contracts-UNIQUE
```

该入口明确列出所有必跑文件；缺测试文件失败，不动态跳过。输出 manifest、源码哈希、依赖版本、JUnit、原始日志、退出码与产物摘要。目录必须新建，避免覆盖旧失败证据。来源哈希只绑定此次本地工作树，不是签名，不替代 #3 的完整候选 gate。

此依赖文件仅固定 dirty-tree 契约诊断的直接依赖。候选 CI 使用 Linux x86_64 / CPython 3.12 的 `requirements-cpu.txt` 完整哈希锁和 `verify.py cpu`，绑定候选、工具、解释器、实际包版本、collection 与 JUnit。线上是否通过必须核对对应候选的真实 CI 记录；GPU 环境的可重建来源和干净 Linux checkout 验收仍是单独要求。

## 可复现 GPU 环境入口

使用 [单机 H20 环境说明](docs/contributing/drv1-gpu-environment.md)中的
`bootstrap_gpu.sh`、制品清单和完整哈希锁，从执行者提供的 wheelhouse 创建新环境。
不继承系统 Python 包，不覆盖原环境，不把同版本的不同原生构建视为同一制品。
主机驱动/工具链仍是明确前提；该入口不是完整 OCI 镜像或原生编译器构建的复刻证明。
安装后必须继续执行冻结候选的完整 CPU/GPU 门槛及明确授权的审查。

## 验收矩阵与剩余工作

2026-12-25 已在 H20 单机上运行一个**未提交快照**：
完整 `CPU_SUITES` 为 907 passed、1 项精确规则允许的 pin-memory skip；
普通 scheduled-resize 六步完成 `4/4→6/2→2/6`，actor 更新版本为 1–6，
两次原生训练状态核对通过，末次八卡显存为 0 MiB、GPU compute 列表为空。
该运行的源码清单 SHA-256 是
`6c33c4cc3b72fa56e8b46ced4537766e82fea0e2c879e32d7912392dae047888`，
证据索引名为 `remote-reconnect-18`。本文本次补充发生在该运行之后，不将新文档冒充被测快照的一部分。
整备 PR 须提供接收者可访问的原始证据位置；不能从该历史快照推断当前 commit/tree 已验收。
这条诊断不能替代其余开启路径、checkpoint/resume、严格资源监督器的 GPU 验证或明确授权的代码审查。

后续历史候选 `7389009bc5e6cc4a47d43173097e979a7ba9ebf7` /
tree `33a2b3668960b214948c716c02e2095546f240d9` 已完成 1037 passed / 一个允许 skip 的
真实 CPU CI 和完整十二臂 GPU 采集、原件重校验。十一臂退出 0，故障臂预期退出 1，
每场 artifact_errors=[]，结束后八卡释放。原始 GPU report SHA-256：
`b1f572c76038714715d28d3328804e09505cf808930ded8d9d4f13956f0dc762`。
这不覆盖本次新增环境锁、bootstrap 或随后的新 tree。

本文保存设计与历史，不硬编码一个会过期的“当前已通过”状态。
实际已验版本、支持范围、环境绑定、最终审查与合入 smoke 以
[维护整备 PR #10](https://github.com/HanlinDu/verl/pull/10) 的发布记录及其原件索引为准；
缺少相应记录时不得宣称已交付。

| 范围 | 发布规则 | 可接受证据 |
| --- | --- | --- |
| producer/analyzer、开关冲突、续训、诊断 | 必须有同候选完整 CPU 报告 | 实际生产方法 + 显式 Ray/设备替身、拒绝负例、JUnit |
| 迁移/组生命周期与真实 Ray/Gloo | 必须从干净 Linux checkout 运行 | Linux 固定环境、完整日志，不能以 AST harness 替代真实边界 |
| 单机八卡 CUDA FSDP2 / hybrid vLLM / GPU-direct | 必须完整验证最终候选和拟发布的环境组合 | 下列全部场景，含适用 critic/GAE、状态核对与退出释放 |
| 多机、其他硬件与后端 | 未验收 | 不从单机结果外推，不删除已有适用门禁来规避验收 |
| 代码审查、替代 PR、合入及主线 smoke | 不能由上述诊断证明 | 本次由所有者授权 AI 自审，不声称独立人工审批；仍核对最新候选、实际合入 tree 与主线 smoke |

GPU 场景必须绑定同一最终候选、模型/数据、resolved config、环境与分析器：

1. resize 关闭普通回归；同框架固定布局对照。
2. 新开关关闭的 `4/4→6/2→2/6`，两方向切换后继续训练。
3. 首批 `2/6→4/4`，无重复生成或训练。
4. worker reuse、retained batch、group reuse 独立与组合臂；包含 startup-fused 开启时 `reuse_group=false/true` 严格配对。
5. checkpoint/resume、actor/critic 与 optimizer/scheduler 状态、异常退出和资源释放。

每场必须独立包含规定训练步数、切换数、样本与版本核对、最终 trace、宿主退出码、进程和显存回归基线。旧 PR 的实验只能提供设计参考。最终 head/tree 变化后重跑适用验收。

## 下一批交付

早期 macOS 的 307 项回归明确排除了 `test_staging_backend_on_cpu.py` 与 `test_dynamic_resize_launcher_on_cpu.py`：
原始 #9 在本机也会分别于 Torch pin-memory probe 原生崩溃和旧 Bash 脚本解析失败。
另有 5 项真实 unified-trace producer 测试依赖 Linux `/proc`，在原始 #9 与整备树均失败。
这段保留为早期失败历史，不是最新 Linux 运行状态。这些用例没有从 CI 中移除；
上面的 Linux 选择包含它们，仍不替代干净候选的完整验收。

- A：保留 #3 的说明、哈希锁、候选/工具/逐场证据绑定与负例；每次发布核对干净 Linux checkout 的真实运行，并明确原有 #3 与维护整备的关系。
- 范围：版本化 policy 提议首批仅要求 H20 单机八卡，不把旧草案的多机门槛变成本轮前置条件；未验收硬件不宣称支持。policy 与候选及证据绑定，远端保护规则未改动。
- GPU 入口：`make-plan` / `execute-case` 串联全部臂的实际启动、输入/环境观察、资源监督及正常/故障/checkpoint 组装；历史成功不替代最终 tree 和环境的验收，CPU 替身不能充当硬件结果。
- 原生证据：已接入 case/candidate 绑定、脱敏的真实 driver 配置、GPU-direct 返回的状态核对事件，以及只读 `collect-trace` 导出。导出不伪造完整 case、状态 verdict 或资源释放结果。
- B：完成组合 CPU 覆盖和真实 Linux 边界，冻结候选，再执行上述 GPU 矩阵与明确授权的代码审查；本次审批方式见 `DRV1_INTEGRATION.md`。
- 集成：准备说明来源与 AI 协助的替代 PR，再明确处置 #9/#5；不自动 approve、merge 或关闭来源 PR。合入后核对实际 tree，并从 `v1` 重跑 smoke。
- 性能：先固定 2/6、4/4、6/2 和预写计划比较；正确性完成不等于已证明净收益。
