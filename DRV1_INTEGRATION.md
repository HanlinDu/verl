# drv1 / v1 协作与验收规则（维护者整备草案）

本文件与 `scripts/drv1/verify.py` 从 #3 的
`e374a391831bc064a5aa95d58e98b78287aca22c` 演进而来；不是远端 #3 已更新、
新候选已冻结或 `v1` 已通过 GPU 验收的声明。

## 1. 当前基线与来源

- 本轮重新 fetch 后，`origin/v1` 为 `257885afe7c8cbe73a45578c2f9ce454ec7651ed`，
  已包含 #4 的 GPU-direct 基座，不再使用 #3 文档中的早期个人基线作为当前主线。
- 维护分支保留 #9 的十个来源提交，来源 tip 为
  `b5a7e30ad3453b7ac966ffa50603743ecb455789`；维护修复以其后的提交追加，不改写来源历史。
- #5 的诊断按当前切换边界适配；旧 PR 的运行结果不替代维护候选的新验收。
- 旧多机分支仅作历史来源，不 reset、不覆盖、不作为整备基底。
- 原始作者意见不是推进前置条件。代码审查、真实测试和主线 smoke 仍是交付条件；
  本次整备的审查授权与技术验收边界见下文。

## 2. 权限和发布边界

默认全部是本地收集或 dry-run。验收工具不 approve、不 merge、不 push、不关闭 PR，
不修改分支保护。`gate --publish` 才会尝试读取发布凭据，且仅允许仓库所有者发布
`drv1/acceptance`。证据失败时，即使传了 `--publish` 也不会读取凭据或发布状态。

CPU CI 保持 `contents: read`，checkout 不保留凭据。训练/测试子进程移除 GitHub token、
askpass、SSH agent、Git 动态配置、Actions token、CI 输出文件句柄与 pytest 隐式筛选参数。
这不是完整主机沙箱：不可信代码仍须在没有写权限 token 的隔离环境运行，
不要把发布凭据装入 GPU 容器。审批不由验收工具代替。

仓库所有者 HanlinDu 已明确授权本次整备由 AI 自行审查、创建 PR，并在确认必要验收通过后合入，
无需另一个人审批。这是**本次维护请求的审批方式例外**，不是独立人工审查已经发生，
也不是对其他 PR 的长期豁免。PR 和逐场 review 必须标明 AI 自审及所有者授权，
不能填写“人工已看过”或伪造他人的 GitHub APPROVED。
CPU/GPU 证据、冻结候选、清理、恢复、实际合入 tree 和主线 smoke 门槛均不因此降低；
服务器实际强制的规则仍须满足，不修改或静默绕过分支保护。

## 3. 硬件范围不是文字豁免

本轮明确不等待多机。`acceptance-policy.json` 将首批支持范围提议为历史 H20 单机八卡配方，
实现目标是 CUDA FSDP2 / hybrid vLLM / GPU-direct；**完成同候选 GPU 验收后才能宣称支持**。
四个 profile 标识保留，但不是四个都成为本轮发布前置条件：

| profile | 设备 | 规模 | 本轮角色 |
| --- | --- | --- | --- |
| `h20-8` | H20 | 单机八卡 | 首批 required profile，必须有真实验收 |
| `h20-16` | H20 | 双机各八卡 | 延后，不宣称支持 |
| `5090-8` | RTX 5090 | 单机八卡 | 延后，不宣称支持 |
| `5090-16` | RTX 5090 | 双机各八卡 | 延后，不宣称支持 |

型号检查使用显式别名精确匹配，而不是子串匹配；例如 `GH200`、`H200` 不能通过 `H20` profile。
未知 SKU 后缀、兼容名称和移动版名称不会自动归入已列型号；新增名称须经规则复核和相应硬件验收。

这是对新维护目标的显式范围调整，不是把旧草案的多机承诺当成已经完成。
policy 必须提交进候选，其 blob 与可信工具完全相同；manifest、CPU/GPU 报告和 NCCL probe
都绑定 policy 哈希，不能用 CLI 参数或漏传报告来降低门槛。调整硬件范围需先修改版本化 policy，
按明确记录的审查授权复核并重新冻结候选。多机数据可独立诊断，但不能混进这份单机 release gate。

**本地 policy 不改变、也不证明远端保护规则的状态。**
任何仍适用的现有保护规则必须在发布前明确核对；若需改变，必须走单独、明确授权的规则更新，
不能静默绕过。所有状态发布和合入仍须满足仓库规则及明确记录的审批授权。

## 4. 固定 CPU 入口

目标是 Linux x86_64 / CPython 3.12，CI 使用 Ubuntu 24.04。
`requirements-cpu.in` 固定直接依赖；生成的 `requirements-cpu.txt` 固定传递依赖与分发哈希，
Torch 明确绑定 Linux CPython 3.12 的 CPU wheel。不要把这个锁装进 CUDA 训练镜像。
`requirements-build.txt` 固定构建工具并验证分发哈希；先安装它，再禁止构建隔离，
让 ANTLR 源码包和本项目的 editable 安装都使用同一套已锁定、可在环境清单中核对的工具。

```bash
python -m pip install uv==0.9.5
uv venv --python 3.12
export SOURCE_DATE_EPOCH="$(git show -s --format=%ct HEAD)"
uv pip install --require-hashes -r scripts/drv1/requirements-build.txt
uv pip sync --require-hashes --no-build-isolation scripts/drv1/requirements-cpu.txt
uv pip install --no-deps --no-build-isolation -e .
.venv/bin/python scripts/drv1/verify.py cpu --output /tmp/drv1-cpu-UNIQUE
```

GPU 使用独立的 243 包制品清单、完整哈希锁与离线 bootstrap，
见 [单机 H20 环境说明](docs/contributing/drv1-gpu-environment.md)。
不要将 CPU 锁装入 GPU 环境，也不要把环境安装成功当成 GPU 验收。
GPU 依赖锁、制品清单与 bootstrap 脚本是运行相关变化，不属于免 GPU 验收的治理文件。

锁文件更新必须经过审查，再重新验收，不能把安装不匹配解释为已有结果仍有效：

```bash
uv pip compile scripts/drv1/requirements-cpu.in \
  --python-version 3.12 --python-platform x86_64-unknown-linux-gnu \
  --generate-hashes --output-file scripts/drv1/requirements-cpu.txt
```

`cpu` 要求干净 checkout；先 collect，再运行完整的显式 suite，不按文件存在与否静默跳过。
验收核对 collection 与 JUnit testcase 身份的一一对应、每个必需模块、summary、失败、重复与跳过。
仅允许现有 pin-memory 能力测试的精确限定 skip，并在具备能力的 GPU 环境保留实际执行证据。
源码 SHA/tree、工具哈希、运行及构建锁文件哈希、
平台、解释器和实际安装包版本都必须对应。**没有 testcase 的漂亮 summary 不算通过。**
除本项目 editable 安装外，不接受运行锁之外的额外分发；构建工具也必须在运行锁中以相同版本保留。

未提交开发树用 `check_contracts.sh` 收集诊断，不能把其 dirty manifest 提升成候选 acceptance。
本机 macOS 的 `/proc`、pin-memory 与旧 Bash 限制仍需在目标 Linux 环境重验。

### 可移植的 GPU 诊断配方

以下命令只打印 JSON 配方，不启动进程、不读取发布凭据，也不生成验收结论：

```bash
python scripts/drv1/verify.py recipe --case combined \
  --model /models/Qwen2.5-1.5B-Instruct \
  --train-file /data/train.parquet --val-file /data/test.parquet \
  --run-directory /evidence/fresh-run
```

配方显式给出 `argv`、环境变量及必须清除的遗留诊断变量，覆盖单机八卡普通基线、固定布局、双向切换、
首批融合、各复用臂、组合臂及 GAE。输入路径由执行者提供，不依赖维护者私人目录。
首批融合明确从 2/6 开始；GRPO 默认每题 4 份、最长 512 token，仍须从实际记录验证非零梯度。

运行方必须在对应 checkout 使用 GPU 环境、确认卡空闲、创建新的仓库外输出目录，
并在启动时分配独占短 `RAY_TMPDIR`、监督超时和记录资源释放。
该生成器不替代这些控制，不替代 `plan.example.json` 所需的完整站点验收适配器。
checkpoint/resume 和故障注入必须走各自的多阶段流程；生成器对它们明确失败，不给出占位成功命令。

### 模型和数据的实际内容身份

`freeze-inputs` 采集本机实际输入的完整 SHA-256，不接受用户填写的 revision 字符串。
在 GPU 环境或能读取同一输入的环境中执行，输出目录须已存在：

```bash
python scripts/drv1/verify.py freeze-inputs \
  --model /models/Qwen2.5-1.5B-Instruct \
  --train-file /data/train.parquet --val-file /data/test.parquet \
  --output /evidence/fresh-run/inputs-before.json
```

采集覆盖模型目录内全部文件（包括 tokenizer/config、所有权重 shard 和本地代码），
不执行模型代码，不下载数据，不抽样代替完整哈希。普通文件符号链接可指向缓存中的 blob；
目录符号链接、不可读子树、悬空链接和非普通文件会失败，不能静默少收文件。
数据可重复传 `--train-file` / `--val-file`，其角色、顺序与重复次数均参与身份计算。
`model_revision` 和 `data_revision` 不含站点绝对路径，因此内容相同的搬迁保留内容身份；
原始路径仍记录在清单中，供 resolved config 对照。

运行结束后重新读取真实输入并要求与运行前一致：

```bash
python scripts/drv1/verify.py freeze-inputs \
  --model /models/Qwen2.5-1.5B-Instruct \
  --train-file /data/train.parquet --val-file /data/test.parquet \
  --reference /evidence/fresh-run/inputs-before.json \
  --output /evidence/fresh-run/inputs-after.json
```

每次采集检查读取期间的 inode、目标、大小、修改时间及模型目录变化。
reference 模式还要求采集器、输入路径和内容与原清单一致；修改、缺失或错误清单返回非零，
不留下成功清单，也不覆盖旧产物。清单不能写进模型目录或覆盖数据输入。

**该命令记录输入身份，不会锁住文件。** 前后相同不能证明训练期间从未被临时替换；
正式适配器仍需使用受控的只读输入或等效隔离，并将前后清单摘要、实际 resolved config
及候选/run 绑定纳入 case 证据。该命令不生成环境身份、`case.json`、人工 verdict，
也不替代尚未完成的站点验收适配器。

### 实际 GPU 环境观察清单

在目标 Linux GPU 环境激活后，使用与训练脚本相同的 `python3`：

```bash
python3 scripts/drv1/verify.py freeze-environment \
  --output /evidence/fresh-run/environment-before.json
```

该命令核对 PATH 中的 `python3` 与采集器位于同一 Python 环境且二进制相同，
读取解释器和 `pyvenv.cfg` 的完整字节摘要，并保存平台、ABI、kernel/libc、
实际 driver/GPU 查询、受限的启动变量及模块搜索路径。
查询失败、超时、N/A、缺设备身份、缺必要模块或采集中途改变都会失败。
输出必须为仓库和 Python 安装目录之外的新文件。

所有可见 distribution 元数据均保留，不能把 overlay 与系统目录中的重复包名
合并成一个看似确定的版本。`selected_metadata` 标明按搜索顺序选择的元数据；
另外独立记录 Torch、Ray、vLLM、NumPy、Transformers、flash-attn、CuPy、
当前 checkout 的 verl 顶层导入路径及文件哈希。
路径解析使用“候选根目录优先”的 `python3 -m` 启动约定，在同一解释器的全新进程中
通过 `importlib.util.find_spec` 保留真实 import finder 顺序，覆盖 editable 导入机制，
不受采集器进程中已导入模块缓存的干扰。探测脚本不主动导入 GPU 包或执行模型代码；
解释器正常启动时的已有 hooks 仍会运行，这不是不可信 Python 环境的安全沙箱。
超时、解析失败、缺模块、非绝对或非普通文件 origin 均失败，不改 PYTHONPATH 来兜底。
启动命令不能私自切换解释器或加载策略。
包中 URL/完整 metadata 文本不原样导出，只保存文本摘要；
不会导出任意环境变量或账号凭据，也不把每次变化的 Ray 输出目录纳入环境身份。
对 Python 原生支持的单文件 `.egg-info`，采集器按标准元数据读取顺序读取并记录
`legacy-egg-info` 文本摘要，不跳过该包；无名称、版本或可读元数据仍然失败。

运行后重新观察并与前一清单对照：

```bash
python3 scripts/drv1/verify.py freeze-environment \
  --reference /evidence/fresh-run/environment-before.json \
  --output /evidence/fresh-run/environment-after.json
```

`environment_id` 是观察内容的确定性摘要，不含采集时间；参考模式同时要求采集器、
路径、driver、元数据和入口文件观察一致，并保留参考文件哈希。

**它不是安装锁、OCI image digest 或完整环境字节证明。**
覆盖范围明确为 `distribution-metadata-and-top-level-origins`：
RECORD 缺失会如实标注，不把包声明的 RECORD 哈希当作已验证全部安装文件。
未覆盖包内其他文件、全部系统共享库或运行时动态加载行为；
`selected_metadata` 也不等于已执行导入后得到的 `__version__`。
正式可复现交付仍需固定实际安装来源/构建产物、保留 GPU bootstrap 配方，
并以同候选 probe 和真实训练补充环境观察。前后清单不替代只读环境或等效隔离。
这个组件不生成 `case.json`、训练 verdict 或人工复核。

## 5. 准备和冻结候选

在可信控制 checkout 中为已经发布且面向 `v1` 的 PR 准备候选：

```bash
python scripts/drv1/verify.py prepare --pr NUMBER --output /tmp/drv1-candidate-UNIQUE
```

工具核对实时 base/head 与 GitHub merge ref 的两个 parent，保存
`candidate.json` 并创建 detached checkout。不以 head SHA 代替 merge tree。
在候选 checkout 中执行命令；可信工具也可以从另一 checkout 调用，测试 import 路径以候选为先。

只有已提交并发布为真实 PR 的代码才能冻结；本地提交本身或未提交诊断快照都不是这样的候选。
base/head/tree、工具或依赖锁变化后，旧报告必须重新验证。

## 6. GPU 收集协议

`nccl_probe.py` 在目标容器通过 `torchrun` 执行 NCCL payload 检查，记录实际 rank、
节点、物理 GPU UUID 与源码身份。缺 UUID、错模型、重复 rank/设备或不同 checkout 都失败。
不要用设备下标或 NVML 采样缺失值冒充物理卡身份。
CUDA 返回的无前缀 UUID 只在生产端与 `nvidia-smi` 的完整物理卡查询匹配后，
才转为规范的 `GPU-...`；原值同时保留在 `cuda_uuid`。MIG、未知设备、查询失败或重复记录均不回退。
验收端仍要求规范物理卡 UUID，并按归一化后的身份拒绝重复，不能直接接受裸 CUDA UUID。

训练计划必须包含以下全部臂，不能只留下原 #3 的三类：

| case | 意义 |
| --- | --- |
| `disabled` | 关闭 resize 的普通回归 |
| `fixed-layout` | 同框架固定布局、无切换对照 |
| `resize` | 新开关关闭的双向 scheduled baseline |
| `startup-fused` | 首批融合，组复用关闭 |
| `worker-reuse` | 仅 worker reuse |
| `retained-batch` | 仅留批提前切换 |
| `group-reuse` | 仅组复用 |
| `combined` | 组合开启路径 |
| `startup-group-reuse` | 首批融合 + 组复用，对比 `startup-fused` |
| `checkpoint-resume` | checkpoint 与真实续训 |
| `critic-gae` | 现有 critic/GAE 回归 |
| `failure-cleanup` | 计划内故障、原始异常与清理；预期非零退出 |

`plan.example.json` 是带占位符的结构示例，不是可直接运行的验收计划。
版本化站点入口 `make-plan` / `execute-case` 已实现，使用下文的 site/probe 配置生成实际计划；
**入口存在和 CPU 测试通过都不代表本候选 GPU 验收完成。**
实际执行仍须使用团队可获取的版本化入口，不能依赖维护者的私人目录。适配器接收：

```text
DRV1_EVIDENCE_DIR, DRV1_CASE, DRV1_RUN_ID, DRV1_CANDIDATE_SHA,
DRV1_CANDIDATE_TREE, DRV1_PROFILE
```

每次运行须产生 `case.json`，绑定 schema、完整 candidate、profile、case、run_id、
不可变 model/data commit 或内容哈希、镜像/环境清单摘要、完成步数、切换和各产物摘要。
每个 case 至少保留：

| 产物 | 必需证据 |
| --- | --- |
| `resolved-config.json` | 完整 `hydra` 对象、捕获的 startup 环境变量、实际 feature arm、记录策略及输入版本 |
| `trace.json` | 原始 trace 与分析日志的名称/哈希、分析器三个源文件的哈希、实际步骤与切换、分析退出码 |
| `training.json` | 正常臂逐步原生 actor 完成事件、batch/version、有限 loss/gradient/LR 及原始日志摘要 |
| `state.json` | 搬移臂的 model/optimizer/scheduler（及 critic）核对；无搬移基线明确 not_applicable，失败臂 aborted |
| `resources.json` | 每张物理 GPU 的运行前/结束显存、遗留 PID、原始采样日志以及整体作业退出记录 |

当前精确定义以 `verify.case_errors` 和测试中的**合成夹具**为准；夹具绝不是硬件证据。
GPU 环境、模型、数据和实际站点命令都需先冻结。layout 数字是全局 worker 数：
单机 `4/4→6/2→2/6`，双机验证时按节点数缩放；不能把单机记录复制到多机报告。

### 原生证据，不是手工填写 verdict

`verify gpu` 将完整候选及 policy 绑定传给子进程；Ray runtime 显式转发这些字段和
startup/verification 开关。启用统一 trace 时，driver/worker 的每个 chunk 都携带同一个 case binding，
driver 在创建训练 worker 前独占写出 resolved configuration。常见 credential 字段以及 URL 中的 userinfo/已知敏感查询参数会脱敏，
并记录 `redacted_paths`；私有凭据应通过单独的站点配置提供，不能把脱敏文件当作可直接复用的认证配置。
原生配置文件还在实际 driver 进程读取首批融合、resize 校验、checkpoint 校验和证据目录
四个环境字段；未设置的字段保留为 null，而非补写 0。它们包含在 `driver_config` 事件的字节摘要内。
适配器应使用这些实际 driver 观察，不可从 launcher 意图反推，也不导出任意环境变量。

bound trace 缺配置文件、字节哈希不符或混入另一个 case 的 chunk 时，原生分析器会失败。
普通未绑定 trace 保持兼容；严格 trace 写失败仍会导致任务失败，但不覆盖已经存在的业务异常。

真实 GPU-direct 返回的 actor/critic tensor、optimizer tensor、scalar 校验结果现在写入
`resize_state_check` 事件。`verified=0` 会如实记录，不会因为 trace 存在就变成“已核对”。
这没有增加同步或搬移 RPC，也不是 CPU 替身已经证明 GPU 正确的声明。

已有一次真实运行后，可以在候选 checkout 中导出它：

```bash
python scripts/drv1/verify.py collect-trace \
  --candidate /path/to/candidate.json \
  --directory /path/to/run/unified-trace/NATIVE_RUN_ID \
  --case resize --profile h20-8 --run-id CASE_RUN_ID \
  --output /path/to/NEW-native-export
```

该命令校验绑定，复制并再次检查原始文件未变化，调用原生分析器，归档 raw chunks，
从真实事件导出步骤、布局变化、原始 `native-state.json` 和 `native-training.json`。
它**不会**生成 `case.json`、伪造 state verdict、填写资源释放或人工复核。
单个 native trace 不等于完整 case；下文的 `execute-case` 组织多段关联、资源采集与故障注入，
而 `collect-trace` 本身不启动这些工作。
`failure-cleanup` 不能拿任意解析失败冒充一次已声明的故障注入。

### 正常 case 的状态语义与组装

固定布局和关闭 resize 的基线没有布局搬移，不能把空检查集合写成
“model/optimizer/scheduler 搬移对比通过”。这两臂的 `state.json` 必须为
`status=not_applicable`、`comparison=no_layout_transition`，components/switches 均为空；
只要原始记录出现任何 switch 或 resize-state 事件，就拒绝这个“不适用”声明。
这只表示**没有适用的布局搬移对比**，不代表无需训练、权重或资源验证。

所有正常臂仍必须具有完整原生 actor-update 序列：步数完整且不重复、
同一 native run 内 batch 只消费一次、版本按实际完成更新逐次递增、
每次更新的 loss/gradient/LR 均存在且有限，且至少一次更新同时有非零梯度和正 LR。
当前标准正常臂从第 1 步开始、无 actor warmup；真实续训由专门的多阶段协议处理。
旧 trace 没有持久 metrics 时不能从控制台或另一场运行补齐。

搬移臂按真实 switch begin/end 区间绑定同一 driver 的 actor（GAE 还含 critic）检查，
核对方向、实际 rank 列表、verified 标志、model/optimizer/scalar 计数和成功切换。
缺失、重复、跨区间或跨 run 的状态记录均失败。
optimizer tensor 数为零只允许在尚无 actor 更新的首批 startup restore，
不能推广成所有切换都可免于 optimizer 状态检查。
门禁会从原始训练/状态事件重新计算这些结论，不只读取摘要的 passed 字符串。

正常臂可以使用已有、同候选的真实产物组装；该命令不会启动训练或填写人工意见：

```bash
python3 scripts/drv1/verify.py assemble-normal-case \
  --candidate /evidence/candidate.json --probe /evidence/probe.json \
  --case resize --profile h20-8 --run-id "$DRV1_RUN_ID" \
  --native /evidence/run/native-export --resources /evidence/run/resources \
  --inputs-before /evidence/run/inputs-before.json \
  --inputs-after /evidence/run/inputs-after.json \
  --environment-before /evidence/run/environment-before.json \
  --environment-after /evidence/run/environment-after.json \
  --output /evidence/assembled/resize
```

输出目录最后一级必须等于 case 名且为新目录。组装核对采集器哈希、reference 链、
原始文件清单、tar 成员与字节、实际 driver 配置/开关、模型和**实际准备后数据**路径，
并重算内容身份和 native 训练/搬移摘要。资源证据还须匹配 case、profile、candidate 和 run。
只忽略受控比较中的输出路径和 trace context 等已命名 bookkeeping，
不忽略记录策略、训练输入路径、seed 或其他训练参数。

`assembled` 不等于 acceptance。正常组装器明确拒绝 checkpoint-resume/failure-cleanup
及多机；特殊臂仍需独立的恢复/故障关联，`plan.example.json` 仍不能当作完整可执行计划。

checkpoint 专项必须覆盖**有下一批预取时的周期保存**，不能只用最后一步保存代替。
新格式的 `drv1-dataloader.json` 将 `data.pt` 绑定到已消费边界，并保存实际 actor 更新数。
loader 状态在取出该批时立即快照；输入指纹则在 AgentLoop 返回真实 prompt tokens 后、
批次均衡重排前采集，不能在尚未分词的 `raw_prompt` 阶段提前要求 `input_ids`，
也不以原始文本哈希替代 token 证据。
采集器核对 `prompts` 与实际 `input_ids` 前缀一致，截取 prompt 对应的 mask/position，
确认同一原始问题的各份采样拥有相同前缀，再归并回 loader 行序；响应内容不进入输入摘要。
缺失、不一致或非普通 CPU 张量直接失败，不为此搬运或同步 GPU。
验收还须关联 `dataloader_checkpoint_saved` / `dataloader_checkpoint_loaded` /
`dataloader_batch_consumed` 与逐步 actor 更新，比较恢复后的 prompt 指纹顺序。
至少覆盖 epoch 内、epoch 边界及后续 epoch；加载记录本身不是数据连续性通过结论。
预取响应会重新生成，而非跨进程重放；具体语义和旧 checkpoint 的拒绝边界见
`DRV1_STABILIZATION.md`。已有旧 checkpoint 及失败记录须保留，不能补写标记冒充新格式。

#### 采集 checkpoint 专项证据

首批 H20 单机方案采用两次独立执行：

1. control 从 4/4 开始训练六步，在第 3 步周期保存，保留该 checkpoint，
   并继续经过 6/2→2/6 的切换与后续训练。不能只训练三步后最终保存。
2. resume 使用**另一个 run ID**，从该第 3 步 checkpoint、6/2 布局恢复，
   继续第 4–6 步。启用 `VERL_CHECKPOINT_VERIFY=1`，记录目录必须在输入 checkpoint 之外。
3. 两次分别收集 native export 和资源/退出记录。恢复阶段不能复用 control 的清理结果；
   其他模型、数据、训练配置必须一致，只有已声明的布局、resume、保存策略和输出 bookkeeping 可不同。

control 结束后，首次记录第 3 步的真实输入文件；resume 完成后重新哈希并对照：

```bash
python3 scripts/drv1/verify.py freeze-checkpoint \
  --candidate /evidence/candidate.json --profile h20-8 --run-id "$CONTROL_RUN_ID" \
  --checkpoint /evidence/control/checkpoints/global_step_3 \
  --output /evidence/checkpoint-before.json

python3 scripts/drv1/verify.py freeze-checkpoint \
  --candidate /evidence/candidate.json --profile h20-8 --run-id "$CONTROL_RUN_ID" \
  --checkpoint /evidence/control/checkpoints/global_step_3 \
  --reference /evidence/checkpoint-before.json --output /evidence/checkpoint-after.json
```

采集器只读文件，不反序列化 checkpoint。要求新格式的数据边界标记、
全部六 rank 的 model/optim/extra 分片，以及保存时同一 control 绑定；
缺片、改动、symlink、错步或错来源均失败。数据边界 JSON 的原始字节也保留并核对，
而不是只相信其中手填的字段。旧 checkpoint 不能经此命令改写或“升级”。

然后关联两阶段及所有 rank 的真实加载记录：

```bash
python3 scripts/drv1/verify.py collect-checkpoint-resume \
  --candidate /evidence/candidate.json --profile h20-8 \
  --run-id "$CONTROL_RUN_ID" --resume-run-id "$RESUME_RUN_ID" \
  --control /evidence/control/native-export --resume /evidence/resume/native-export \
  --control-resources /evidence/control/resources --resume-resources /evidence/resume/resources \
  --checkpoint-before /evidence/checkpoint-before.json \
  --checkpoint-after /evidence/checkpoint-after.json \
  --loads /evidence/resume/checkpoint-verification --output /evidence/checkpoint-proof
```

它要求两个不同 native run、control 六次与 resume 三次实际更新、
正确的起始 actor 版本、两阶段切换后的训练，以及第 4–6 步 prompt 指纹和 epoch 一致。
保存/加载事件必须对应同一 `data.pt` 和已消费边界。
两阶段的 `actor_rollout_ref.rollout.n_gpus_per_node` 必须是整数并与
`rollout.n_gpus_per_node` 一致；只有先验证该别名和已声明的初始拓扑后，比较器才归一化这项差异。
温度、TP 大小、dtype 等其他 rollout 设置仍须一致，不忽略整个 rollout 配置。
六个 actor rank 都须有 model/optimizer/lr_scheduler/RNG 的完整本地状态签名；
加载记录必须来自 resume 配置捕获的目录并绑定 resume run ID。
每阶段分别要求真实退出 0、无遗留后代/compute PID、显存回归基线，并核对物理 GPU 位置。

输出保留原始 phase/rank/input/resource 产物及 `checkpoint-resume.json`。
门禁不再接受单独的人工 `checkpoint_resume=true` 复核项；必须同时提供该专项证据，
且 control 与 case 主体的配置、训练、切换、trace 和资源记录一致。
`collected` 仍不是 acceptance，也不会填写人工意见。

将专项证据和覆盖整个两阶段流程的输入/环境观察组装成完整 case：

```bash
python3 scripts/drv1/verify.py assemble-checkpoint-case \
  --candidate /evidence/candidate.json --probe /evidence/probe.json \
  --profile h20-8 --run-id "$CONTROL_RUN_ID" --proof /evidence/checkpoint-proof \
  --inputs-before /evidence/inputs-before.json --inputs-after /evidence/inputs-after.json \
  --environment-before /evidence/environment-before.json \
  --environment-after /evidence/environment-after.json \
  --output /evidence/assembled/checkpoint-resume
```

组装器和门禁都重新核对完整专项 bundle：两阶段 tar 内的实际 producer 字节、
原始配置/事件、分析器身份、输入清单 reference 链、逐 rank 原文件和资源日志。
只保留一个正确摘要、遗漏原始文件，或重算摘要却与归档事件不一致，均不能通过。
未列入清单的必需文件在读取前即被拒绝。

case 主体报告 control 的六步；`phase_executed_updates` 明确记录 control=6、resume=3，
不把两次执行的九次更新伪装成一次六步运行。恢复段继续保存在专项证据中。
这个入口不启动训练，不生成 review，也不发布 acceptance。
下文 `execute-case` 已连接各采集和组装入口，但尚待目标 Linux/GPU 验证。
`plan.example.json` 只展示格式，实际路径和摘要须通过 `make-plan` 生成。

#### 组装受控故障 case

故障前缀只核对其第 1–2 步训练窗口内的调度提案；计划中的 `step=-1`
是训练前初始分配，不是一次训练期切换。窗口内仍必须只有第 2 步的唯一提案，
并与实际 accepted 提案、切换开始及故障时间戳对应；不能借初始化标记掩盖额外或缺失的切换。

`assemble-failure-case` 仅组装 H20 单机八卡的原生故障产物，不会启动故障训练。
上层执行器须在本候选绑定的 `failure-cleanup` 臂中，配置
`DRV1_RESIZE_FAULT_JSON` 的 `scope=candidate`、本次 `run_id`、`rank=0`、
`old_ranks=[0,1,2,3]`、`new_ranks=[0,1,2,3,4,5]` 及新的绝对 `record_dir`，
并设置 `schema=1`，不添加其他字段。注入位于首个 4/4→6/2 切换的 precheck，
在构建目标运行时之前先独占写出 receipt，再抛出原始 `RuntimeError`。
receipt 包含实际 Linux boot/time-namespace 与 monotonic 时间；无法取得时不能制造时间域。

本臂须从第 1 步开始计划六步、无 warmup，开启原生 trace、resize verification
及 weight recording，设置 `trainer.save_freq=-1`，使用全新的训练、权重和故障记录目录。
预期在第 2 步完成 actor 更新及普通权重同步后，因首次 resize 的 precheck 故障中断：
已返回的 trainer step 只有 1，实际 actor 更新数为 2；二者不得混为零步或完整六步。
不允许出现成功切换、搬移检查、后续权重发布、完成训练或 disk checkpoint。

实际训练须先由 `observe-resources` 包裹执行并结束，再收集输入和环境 after 清单。
使用对应的 driver native run 目录及同次运行的物证：

```bash
python3 scripts/drv1/verify.py assemble-failure-case \
  --candidate /evidence/candidate.json --probe /evidence/probe.json \
  --profile h20-8 --run-id "$DRV1_RUN_ID" \
  --directory "/evidence/failure/training/unified-trace/$NATIVE_RUN_ID" \
  --training-directory /evidence/failure/training \
  --fault "/evidence/failure/faults/resize-fault-${DRV1_RUN_ID}-rank0.json" \
  --weights /evidence/failure/weights --resources /evidence/failure/resources \
  --inputs-before /evidence/failure/inputs-before.json \
  --inputs-after /evidence/failure/inputs-after.json \
  --environment-before /evidence/failure/environment-before.json \
  --environment-after /evidence/failure/environment-after.json \
  --output /evidence/assembled/failure-cleanup
```

组装器执行两种分析且保留两者原始输出：正常分析必须以 1 退出，明确缺少
`training_complete`；`--failure-prefix` 必须以 0 退出且标为 `expected_failure`，
核对批次、更新、同步、请求和故障时钟的前缀。后者不是成功训练，不能替代正常分析。
实际 job log 必须包含同一注入 marker 的原始异常，资源证据必须为退出 1 且独立释放；
超时 124、其他崩溃或仅声称已释放均不符合本臂。

门禁重新核对 tar 中的 producer 字节、driver 配置、receipt、分析输出、逐权重原文件
和资源日志，不只相信 `failure.json` 的布尔摘要。每个已完成同步必须有所有初始 rollout
物理 GPU 的唯一应用记录，设备须属于 probe；缺失采样不等于未发布或零占用。
权重比较强度仍按实际记录区分，`sampled-match` 不是全量 rollout 权重相等。
采集中新增 chunk/权重文件、源内容变化、跨运行拼接和脱离原件的摘要均拒绝。

**组装成功返回 0，但被测训练仍然退出 1。** 完整站点适配器不得把组装命令的 0
冒充该故障臂的训练退出码，也不得忽略组装失败。当前仅有 CPU harness/合成设备的集成回归，
未完成本候选的目标 Linux/GPU 实测；该入口不填写人工复核、不发布 acceptance。

#### 捕获真正送入训练的数据

启动脚本可能把原始 parquet 转换成 `train.verl.parquet` / `val.verl.parquet`。
不能用原文件哈希冒充实际训练输入。设置一次性的 `DRV1_INPUT_MANIFEST` 后，
脚本会在数据准备成功后、训练开始前，对实际路径调用 `freeze-inputs`；
未设置或为空时不增加采集命令。采集失败会原样非零退出，不继续启动 GPU 训练。
数据准备自身的非零退出也会在单独的赋值步骤传播，不再被 `eval` 的成功退出吞掉。

先应用配方的 `unset_environment`，再设置本次 `DRV1_INPUT_MANIFEST` 新路径。
结束后用 before 清单中的实际路径执行 reference 复核。
受控比较应使用相同的准备后数据路径；若需要转换，可显式使用一个受控共享
`DYN_RESIZE_DATA_DIR`，不要仅因文件内容相似就忽略不同训练路径。
实际 driver 的输入若被命令行额外覆盖而与清单不符，组装必须失败。
启动脚本要求现代 Bash；macOS 系统 Bash 3.2 不能替代目标 Linux shell 验证。

`failure-cleanup` 保留分析器真实非零退出和预期错误记录，不要求把失败 trace 改成“成功训练”。
该臂的训练与分析预期退出码均为 1；超时 124 或其他意外失败不能冒充计划故障。
健康运行仍必须通过正常 trace 检查，不能借故障臂放松。

### 单机作业资源观测器

`observe-resources` 是版本化站点适配器的一个组成部分，不是完整 GPU case。
在干净候选 checkout 中，用相同候选的 NCCL probe 和由上层分配的 32 位小写十六进制
`DRV1_RUN_ID` 包住实际本地训练命令：

```bash
python scripts/drv1/verify.py observe-resources \
  --candidate /evidence/candidate.json --probe /evidence/probe.json \
  --profile h20-8 --case resize --run-id "$DRV1_RUN_ID" \
  --timeout 1200 --settle-timeout 60 \
  --output /evidence/fresh-resource-run \
  -- bash verl/experimental/one_step_off_policy/shell/run_dynamic_resize.sh
```

模型、数据及 feature arm 仍需由上层依据配方显式设置；此例不是可直接替换整个
`plan.example.json` 的训练计划。仅适用本机新建的作业及 Ray 进程，
不覆盖复用的外部 Ray 集群或其他节点。

观测器要求独立、单线程 Linux CLI 进程，起初没有子进程或既有 subreaper 责任，
且 SIGCHLD 使用默认处理，避免自动回收或其他 handler 丢失真实退出码。
运行前核对八张物理 GPU UUID、型号、hostname 与 probe，要求没有 compute 进程；
查询缺失、非零退出、超时、N/A、重复 UUID、MIG 或逻辑卡号均失败，不写假零。
模型目录与数据只读隔离仍由站点执行环境负责。

启动训练前启用 Linux child-subreaper，使双重 fork / 新 session 后失去父进程的
worker 仍归该监督器。结束后保存逐 PID 的 start ticks 和回收退出码，
用内核 `waitpid` 的 ECHILD 结果确认后代已空，而不以一次空 PID 采样代替清理证明。
不读取 `/proc/*/environ`、不靠进程名猜归属，也不调用全局 `ray stop`。
这不是对恶意进程的安全沙箱。

原始 GPU 查询、命令退出、子进程边界和清理期间采样写入 `resource-samples.jsonl`；
训练日志与实际退出码写入 `job.log` / `job.json`；派生 `resources.json`。
每张卡的末次显存须不超过实测基线，GPU compute PID 必须为空。
无法归属的 GPU PID 同样阻止放行，但不会被自动标为本作业或被杀掉。
正常退出后最多等待 `settle-timeout`，每次 GPU 查询另有 10 秒上限。
超时仅终止本次新建训练进程组；脱离该组的残留 worker 如实报告，不进行全局清理。

资源采集失败返回 125；资源确实释放时保留训练命令退出码，包括非零及超时 124。
`released` 仅表示资源观测完成，不代表训练正确或故障注入符合预期。
键盘中断及其清理二次错误不能覆盖原始异常。
门禁同时要求资源状态、原始作业日志摘要、真实退出码和子进程边界，不接受缺失这些字段的旧摘要。

当前已有本地合成设备边界测试；原生 Linux subreaper 测试只能在 Linux 执行，
不能以 macOS 上的 skip 当成通过。**本轮观测器尚待目标 Linux/GPU 实测。**
上层仍须组合输入、环境、原生 trace/state、checkpoint 多段和故障 provenance，
并将这些资源文件与同一 case/run 的其他产物归档；不会自动生成完整 case 或人工复核。

### 版本化站点执行入口

`execute-case` 是仓库内的单机执行适配器，涵盖表中全部 case，不依赖私有站点脚本。
当前仅有 CPU 协议与合成设备回归，**尚未在目标 GPU 环境验证，不是已验收支持声明**。
它要求干净的真实 merge candidate、同候选完整 NCCL probe，以及已安装的目标 Python/GPU 环境；
不会下载模型、安装依赖、读取发布凭据、填写人工意见或发布状态。

在目标机将 `scripts/drv1/site.example.json` 复制到 checkout 外的新配置文件，
填写已有模型和数据的绝对路径、可写 `work_root`、短路径 `ray_root`。
`work_root` 不得覆盖 checkout、Python 安装、模型或源数据。`ray_root` 必须存在，
解析后的路径最多 16 字节（Linux 一般使用 `/tmp`），每个 phase 独占创建新的短 Ray 目录。
所有参数显式写入 JSON；未知字段、不支持的 profile、非法 batch 几何或缺少输入会提前失败。
这不是依赖锁：实际环境仍由 `freeze-environment` 与固定环境配方共同约束。

先完成候选 NCCL probe，再在**同一候选、同一 GPU Python 环境**生成完整计划：

```bash
python3 scripts/drv1/verify.py make-plan \
  --site /evidence/site.json --probe /evidence/probe.json \
  --output /evidence/plan.json
```

计划固定解释器、实际适配器路径、site/probe 原文件摘要，并列出全部十二个 case；
该命令本身不训练。不要手填 `plan.example.json` 中的摘要占位符。site、probe 或源码变化后重建计划。
默认配方使用六步、确定的数据 seed、FSDP2 / GPU-direct，禁用 profiler 和外部 Ray 集群。
不同 case 共用 `work_root/prepared-data` 的实际转换后路径，保持受控比较和续训的输入路径一致。
该目录必须由本候选/站点首次创建并带有输入原文件摘要标记；已有无标记目录、符号链接、
外来文件或源数据变化均拒绝，不覆盖用户原有数据。失败残留保留，换新的工作根目录重新开始。
作业按 `gpu` 的既定顺序串行执行；不要用同一工作根目录并行运行多套计划。

实际收集：

```bash
python scripts/drv1/verify.py gpu \
  --candidate /evidence/candidate.json --profile h20-8 \
  --probe /evidence/probe.json --plan /evidence/plan.json \
  --timeout 7200 --output /evidence/NEW-collection
```

`make-plan` 输出建议的外层 timeout；须覆盖 checkpoint 的两次训练、释放等待和内容哈希采集。
site 的 `timeout` 限制单次训练，不能拿 `gpu --timeout` 的整体中断代替已验证资源释放。
SIGTERM 转为中断并交给已有监督器清理本次作业；SIGKILL/宿主失联下不能承诺清理已经完成，
也不盲目重启。检查原始回执与实际进程后再决定后续动作。

每个 phase 按顺序执行环境 before、资源监督下的训练、实际输入 after、环境 after、
原生分析，再进入对应组装器。首个输入清单仍由 launcher 在转换完成后、训练前生成。
checkpoint 臂实际运行完整六步 control 并周期保存第 3 步，再用独立 run ID 从六卡布局恢复，
验证 checkpoint 前后字节、逐 rank 加载、提示顺序与两阶段输入/环境一致性。
profiler 的 `save_dir` 只是输出位置，在受控比较中忽略；其开关和其他行为参数仍必须一致。

故障臂只有原始训练退出 1、资源监督有效、前缀及原件组装通过才返回 1；
健康臂成功返回 0。`phase.json` 分开保存 `training_exit_code` 和 `supervisor_exit_code`：
采集失败的 125 不能冒充训练本身的退出码，组装器的 0 也不能覆盖被测故障的 1。
失败、中断、旧目录、缺证据或错误的返回码均停止流程，不自动换后端或继续下一臂。

训练、checkpoint 和中间证据保留在 `work_root/<case>-<run_id>/`，不会自动删除旧产物。
完整 case 通过校验后复制到收集器保留的空 case 目录，并在复制后再次执行原件门禁；
site、phase 配方及两阶段输入/环境清单一起归档。`execution.json` 只记录采集来源，
`execution-result.json` 记录适配器最终结果；它们都不替代独立 review 或 acceptance gate。

工具在训练前检查 NCCL probe 与整个计划，缺物证立即停止并保存失败。
返回 `collected` 只表示收集协议完成，不是最终 acceptance。
所有正常臂至少六步并完成其配置的步数；配对臂仅允许指定 feature flag 和输出目录 bookkeeping 不同。
记录策略、题序、模型、数据、seed 等变化不能归因成某个机制的收益。

## 7. 操作人复核、gate 与主线

操作人读完原始日志后另写 review JSON；逐 case 绑定 run_id、log SHA 与 case SHA，
填写资源释放、批次只消费一次、状态/权重、有限 loss、恢复及故障等观察。
本次被所有者授权的 AI 自审也必须实际阅读对应原件，并在 `reviewed_by` 和 `notes` 中明确身份与方式；
不能把自动生成的指标检查冒充人工或独立审查。验收工具不会自动填写这些复核项。
原始服务器路径、节点和 GPU 身份保留在受控证据存储，
不要直接提交到公开 PR。

```bash
python scripts/drv1/verify.py gate \
  --candidate /path/to/candidate.json --cpu /path/to/cpu/report.json \
  --gpu /path/to/h20-8/report.json \
  --observations /path/to/review.json
```

默认只输出判定。需要发布时，所有者才明确添加 `--publish --evidence-url HTTPS_URL`，
工具会再次核对远端 PR 与 `v1`。这些文件是无签名操作人证据；哈希能拒绝错版本或事后改动，
不能证明操作人诚实、数学结果正确或完成独立审查。

合入后先运行 `post-merge --candidate ...` 验证实际合入 tree/parents，再检查 push CI 和主线 smoke。
`tree_verified` 本身不代表 smoke 已运行。协作者最终从验收后的最新 `v1` 开发。

## 8. 交付边界

实现、诊断和发布状态必须分开。工具、锁文件、CI、站点入口及单臂诊断的存在，
不等于维护候选或 `v1` 已通过验收。以对应 PR 的真实候选清单、原始结果、
技术 gate、公开标明审查方式的复核记录、实际合入 tree 与主线 smoke 为准。

完整 A 要求干净 Linux 候选的真实运行和失败负例；完整 B 要求同候选的完整 GPU 矩阵。
base/head/tree、工具、policy 或依赖变化后按规则重新验证，不回填旧证据。
当前发布状态写入对应 PR 与受控证据索引，不用本文的静态文字替代运行和审批回执。
