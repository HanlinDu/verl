# drv1 单机 H20 离线环境

Last updated: 2026-12-26.

这个入口重建 Python/CUDA 用户态依赖，不安装驱动、不更改已有环境，也不自动运行训练、
发布 acceptance 或合入 PR。安装、依赖检查和 NCCL 探针通过都不能替代最终候选十二臂验收。

## 支持边界

- 安装目标：Linux x86_64、CPython 3.12、uv 0.9.5。整备验证使用 Ubuntu 24.04.3、
  CPython 3.12.3、glibc 2.39 和现有 CUDA 13.0.2 工具链。
- GPU 验收目标：单机八张 H20、CUDA FSDP2、BF16、hybrid vLLM、GPU-direct；
  控制配方是 Qwen2.5-1.5B-Instruct / GSM8K。其他模型、硬件、拓扑与后端不能据此外推。
- 主机必须已经提供兼容 NVIDIA 驱动、CUDA 工具链、`nvidia-smi` 和正常的 `/proc`。
  本文件不是完整操作系统/OCI 镜像的重建证明，也不是原生编译器构建逐位可重现的声明。
- 实际接受的 commit/tree、环境清单、CPU/GPU 原件和主线 smoke 由整备 PR 的发布记录绑定；
  不能把本文或一次成功安装当成 `v1` 已通过验收。

## 制品来源

[完整制品清单](../../scripts/drv1/gpu-h20-cu130-artifacts.json)记录 243 个包的精确版本、
wheel 文件名、大小、SHA-256、原始 METADATA 字节哈希及来源。
[安装锁](../../scripts/drv1/requirements-gpu-h20-cu130.txt)只允许这些版本和哈希。

多数 wheel 来自清单列出的公开分发地址。可以使用镜像或受控文件传输，但最终文件必须与
原始清单的完整哈希相同；同名、同版本、安装成功均不能替代此核对。

以下两个 wheel 必须由维护者通过受控制品存储提供：

- vLLM `0.23.1.dev0+g0fc695fc6.d20260616`：保存既有部署的 Python 文件和十个原生二进制。
  来源 commit 与既有补丁摘要在清单中；不是官方同版本 wheel。
- FlashAttention `2.8.3`：按原安装 RECORD 核对并封存的原生构建。
  不能假定任意同版本 wheel 与它 ABI/内容相同。

两者均保留原有许可/作者元数据，并曾在不继承系统包的新 venv 中完成全部包文件的
逐字节恢复核对。未拿到这两个固定制品时，应报告缺失，不能换用另一个构建并沿用验收结论。
原始 GPU 日志、节点标识和训练 checkpoint 不应作为公共 wheel 包发布。

ANTLR 4.9.3 和 pylatexenc 2.10 使用清单中的固定源码分发包，
由 `requirements-build.txt` 中的 setuptools 84.2.1、wheel 0.45.1、packaging 25.0 构建。
构建时设置 `SOURCE_DATE_EPOCH=315532800`、`PYTHONHASHSEED=0`，使用 CPython 3.12 和
`uv build --offline --no-build-isolation --wheel`。每个源码包的两次独立构建已得到相同 wheel 哈希；
重新构建仍须核对清单，而不是仅核对包版本。

## 最小入口

把清单中的 wheel 放入一个执行者指定的目录。路径不必与维护者机器相同。
输出目录必须不存在，建议放在仓库外；已有目录或符号链接会被拒绝，不会覆盖旧 venv。

```bash
WHEELS=/srv/drv1-artifacts/h20-cu130/wheels
ENVIRONMENT=/srv/drv1-environments/baseline-01

PYTHON=/usr/bin/python3.12 bash scripts/drv1/bootstrap_gpu.sh \
  --wheelhouse "$WHEELS" \
  --output "$ENVIRONMENT" \
  --python /usr/bin/python3.12 \
  --uv /usr/local/bin/uv \
  --cuda-home /usr/local/cuda
```

`--python`、`--uv` 和 `--cuda-home` 指向本机实际已有的安装；示例不是私人目录前置条件。
先只验证制品时，另选一个新的输出目录并加 `--verify-only`。此模式可以在非 GPU 主机运行，
不安装包、不调用 uv，也不产生 GPU 验收结果。

入口会：

1. 拒绝缺失、改写、链接、重复或越界的 wheel，核对完整文件哈希及安装锁的一致性。
2. 检查安装平台和工具版本，新建 `include-system-site-packages=false` 的 venv。
3. 使用 `uv pip sync --offline --no-index --require-hashes --no-build` 从本地 wheel 恢复。
4. 运行 `uv pip check`，核对完整包集合、版本、来源目录及 METADATA **原始字节**。
   不用会转换 CRLF 的文本读取来比较 wheel 字节哈希。
5. 保留命令、原始日志、退出码和哈希；输出 `bootstrap.json` 和 `run-python`。

`bootstrap.json` 的 `gpu_acceptance` 始终为 false。失败的新目录保留供诊断，
修复后使用另一个新目录，不静默覆盖原始失败。

## 使用恢复后的环境

从对应源码 checkout 调用生成的包装器：

```bash
"$ENVIRONMENT/run-python" -c 'import torch, vllm; print(torch.__version__, vllm.__version__)'
"$ENVIRONMENT/run-python" scripts/drv1/verify.py freeze-environment \
  --output /srv/drv1-evidence/fresh-run/environment.json
```

先创建新的证据目录。包装器只为子进程设置环境，不修改当前 shell 或原 venv：
它固定新解释器、移除继承的 `PYTHONHOME` / `PYTHONPATH`，优先加载新环境中的 Torch/NVIDIA 库，
并保留主机驱动/兼容库的标准搜索目录。不要直接使用可能优先加载旧库的全局
`LD_LIBRARY_PATH` 来声称已经切换环境。

该配方从源码 checkout 运行，不需要安装历史 `verl[vllm]` extra；
该 extra 的版本范围不能充当这份专用环境锁。不要随后使用无锁 `pip install -U` 改动环境。
任何依赖变化都需要新环境清单和相应验证。

## 三个有意的版本调整

原提供的环境可以运行诊断，但其已安装分发元数据与依赖声明存在差异。
新的组合显式选择 Transformers 5.5.1、cuDNN 9.19.0.56、NCCL 2.28.9 来满足声明，
并补齐独立 cryptography wheel 所需的 CFFI 1.16.0 与 pycparser 2.22。
原环境没有被覆盖；不能把原环境的 GPU 结果自动改标为新组合的结果。

还应检查实际导入位置及已加载库，而不只看 `pip list`：
Torch/vLLM/FlashAttention 等应来自新 venv，NCCL 与 cuDNN 不应暗中来自旧 Python 环境。
重建后继续执行绑定候选的原版数值探针、完整矩阵、原件审查和技术 gate；
完整命令及证据契约见 [整备说明](../../DRV1_INTEGRATION.md)。
