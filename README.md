# OasisKV on SGLang (DeepSeek-V4 Flash)

本分支（`oasiskv`）基于 SGLang 与 HiSparse，实现了论文 [**OasisKV: Scaling In-Decode KV Cache Beyond HBM with Lookahead Sparse Prefetching**](https://arxiv.org/abs/2608.08097) 的核心单机预取架构。

> **支持范围说明**：本仓库当前面向且**仅支持 DeepSeek-V4 Flash**（结合 HiSparse C4 分层稀疏存储与 EAGLE-3 / DSPARK lookahead）。

---

## 1. 论文方案简介

在长上下文与长推理链（reasoning / agentic）场景下，LLM 推理的 decode 阶段主要受限于 **HBM 容量与带宽墙**：每条请求都需要保留完整 KV Cache，导致并发 batch size 受限、系统吞吐饱和。传统的 KV 卸载（on-demand KV retrieval）虽可将完整 KV 移至 CPU 内存，但检索与 PCIe 传输位于 decode 关键路径上，会显著拉长 TPOT。

**OasisKV** 提出了一种面向内存层次的 **Lookahead Sparse Prefetching** 方案：

1. **复用投机解码作为免费 Lookahead 信号**：利用现有的 draft 模型（如 EAGLE-3 或 DSPARK）生成 1 个前瞻 draft token，将当前真实 token 与 draft token 成对送入目标模型前向（共享权重读取与驻留 KV，且只提交真实 token、丢弃 draft token），无需额外训练专用预测器即可提前一步预测下一 decode step 所需的重要 KV 块。
2. **有界 HBM 工作集 + CPU Host 全量存储**：将全量 KV Cache 卸载到容量更大的 CPU Pinned Memory，GPU HBM 仅保留固定预算的热工作集，从而突破 HBM 容量瓶颈、提升并发请求数。
3. **异步后台预取流水线与增量替换**：将预测结果与当前 GPU 驻留集做差集（Delta Selection），命中块原地保留零传输，未命中块按 LRU 策略替换；在独立后台 CUDA Stream 上逐层异步执行选择与 H2D 传输，与前台计算（Attention / FFN 及下一步早层）重叠以隐藏跨 PCIe 传输延迟。

---

## 2. DeepSeek-V4 Flash 上的实现

本分支在 SGLang 原有 DeepSeek-V4 Flash 与 HiSparse 基础设施之上，通过 `--enable-hisparse` 与 `prefetcher="oasiskv"` 实现了上述核心机制：

### 2.1 整体执行流程

1. **成对前向与 Root-only 提交**
   - 强制固定 lookahead 形态为 `steps=1, topk=1, num_draft_tokens=2`（DSPARK 固定 `block_size=1`），由 EAGLE-3 或 DSPARK 产生下一 token 提案。
   - 目标模型按 request-major `[normal, draft]` 成对执行前向，仅提交真实 token（`accept_lens=1`），始终丢弃 draft token。仅真实行更新 draft 上下文 KV 与 DeepSeek-V4 的 C4 历史，draft 产生的未提交 C4/C128 临时状态会被清理回滚。
2. **C4 分层存储与原生 Indexer 预测**
   - 完整 C4 KV（每条逻辑 C4 条目覆盖 4 个原始 token）存储在 CPU Pinned Host Pool 中，GPU HBM 仅保留 `device_buffer_size` 大小的固定热槽位；C4 Indexer 与 C128 KV 保留在 GPU 上。
   - 每层前向由 DeepSeek-V4 原生 C4 Indexer 计算真实行与 draft 行的 Top-K：真实行 Top-K 负责当前步缺失 C4 的同步补载并供 real/draft 共享同一工作集完成 Attention；draft 行 Top-K 经 `OasisKVPrefetcher` 截取 `prefetcher_config.size` 个逻辑条目作为下一步预取候选。
3. **双后台流与跨步 CUDA Graph 流水线**
   - 后台维护 `select`（只读 LRU 规划）与 `transfer`（Host-to-Device 直接拷贝 + 映射发布）两条独立 CUDA Stream，并通过 external CUDA events 与前台图解耦衔接。
   - **层内依赖**：前台在真实 miss 补载后触发 `prediction_ready`，`select` 流并发执行只读 LRU 规划（不改动活 KV）；`transfer` 流同时等待 `selection_done` 与本层 Attention 读完成事件（`read_done`），随后将缺失 C4 KV 直接拷入驻留槽并发布新映射元数据，与当前层 FFN、后续层及下一步早层计算重叠。
   - **跨步流水**：前景 CUDA Graph 尾部不做全模型后台汇合，下一步执行到对应层时才通过 `consume_layer` 等待该层上一步传输完成；Root-only C4 晋升仅需等待选择阶段元数据读完，短序列传输不覆盖晋升槽位、长序列传输不覆写预留最新槽位。

### 2.2 核心模块位置

| 模块 | 主要文件 | 职责 |
| --- | --- | --- |
| Lookahead 参数与契约 | `python/sglang/srt/arg_groups/speculative_hook.py`<br>`python/sglang/srt/speculative/oasiskv_lookahead.py` | 校验 `prefetcher="oasiskv"` 配置，构建 `[normal, draft]` 成对 batch 与 root-only 提交 |
| Draft Worker 适配 | `python/sglang/srt/speculative/eagle_worker_v2.py`<br>`python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py` | EAGLE-3 与 DSPARK 提案接入、root 特征回传与 logprob 索引修正 |
| C4 Indexer 与模型接入 | `python/sglang/srt/layers/attention/dsv4/indexer.py`<br>`python/sglang/srt/models/deepseek_v4.py` | 真实行 miss 补载、real/draft 工作集复用、draft Top-K 预取提交 |
| 预取调度与跨步 Graph | `python/sglang/srt/managers/hisparse_prefetcher.py`<br>`python/sglang/srt/managers/hisparse_coordinator.py`<br>`python/sglang/srt/managers/oasiskv_v4_graph.py`<br>`python/sglang/srt/mem_cache/oasiskv_async.py` | `OasisKVPrefetcher`、每层预取任务环、external-event 后台图捕获与回放、请求回收同步 |
| V4 Graph 辅助内核 | `python/sglang/srt/layers/attention/triton_ops/oasiskv_v4.py` | 已提交历史候选过滤（`filter_history_candidates`）与热槽元数据发布（`publish_hot_metadata`） |

---

## 3. 未实现说明（PD 分离与远程部分拉取）

论文 §4.4 提出的 PD 分离架构下的远程部分拉取（Remote Partial Fetching）机制在本分支中尚未实现，包括准入阶段的初始稀疏 KV 部分传输以及解码阶段按需跨节点异步网络预取。当前实现仅支持单机非 PD 分离部署，全量 KV 卸载与异步预取均基于本机 CPU Pinned Memory 与 PCIe 链路完成。

---

## 4. 启动与使用（DeepSeek-V4 Flash）

### 4.1 使用 EAGLE-3 Draft 启动

确保环境已安装适配的 NVIDIA CUDA、PyTorch 与 SGLang 依赖，并准备好 DeepSeek-V4 Flash 目标权重及其兼容的 EAGLE-3 权重：

```bash
python -m sglang.launch_server \
  --model-path "$DSV4_MODEL_PATH" \
  --speculative-draft-model-path "$DSV4_DRAFT_MODEL_PATH" \
  --trust-remote-code \
  --tp 4 \
  --disable-radix-cache \
  --max-running-requests 4 \
  --enable-hisparse \
  --hisparse-config '{"device_buffer_size":4096,"host_to_device_ratio":4,"prefetcher":"oasiskv","prefetcher_config":{"size":512}}'
```

### 4.2 使用 DSPARK Draft 启动

在上方命令基础上指定 `--speculative-algorithm DSPARK`（若目标权重已内置 DSPARK 权重，可省略 `--speculative-draft-model-path`）：

```bash
python -m sglang.launch_server \
  --model-path "$DSV4_MODEL_PATH" \
  --speculative-algorithm DSPARK \
  --speculative-draft-model-path "$DSV4_DSPARK_MODEL_PATH" \
  --trust-remote-code \
  --tp 4 \
  --disable-radix-cache \
  --max-running-requests 4 \
  --enable-hisparse \
  --hisparse-config '{"device_buffer_size":4096,"host_to_device_ratio":4,"prefetcher":"oasiskv","prefetcher_config":{"size":512}}'
```

### 4.3 关键配置说明

- `device_buffer_size`：每个请求在 GPU HBM 中保留的逻辑 C4 槽位数（1 个 C4 条目 = 4 个原始 token）。
- `host_to_device_ratio`：Host Pinned Pool 与 Device Buffer 的容量比值，决定 CPU 侧可容纳的总上下文规模。
- `prefetcher`：设为 `"oasiskv"` 启用 lookahead 预取模式。
- `prefetcher_config.size`：每步预取的逻辑 C4 条目数（例如 `512` 对应 `2048` 个原始 token，不得超过 `device_buffer_size`）。
- `--disable-cuda-graph`：可选参数，用于关闭 CUDA Graph 以进行 eager 模式对照调试。

---

## 5. 测试与验证

### 5.1 单元测试（无需权重与 GPU）

在仓库根目录执行以下测试，覆盖 Lookahead 契约、Root-only 提交、DSPARK 适配、Prefetcher 配置与 V4 后台图逻辑：

```bash
PYTHONPATH=python python -m pytest -q \
  test/registered/unit/managers/test_oasiskv_v4_graph.py \
  test/registered/unit/mem_cache/test_oasiskv_v4_graph_kernels.py \
  test/registered/unit/spec/test_oasiskv_lookahead.py \
  test/registered/unit/spec/test_oasiskv_commit.py \
  test/registered/unit/spec/test_oasiskv_dspark.py \
  test/registered/unit/test_hisparse_prefetcher.py \
  test/registered/unit/managers/test_hisparse_dspark.py
```

### 5.2 CUDA Graph 回归测试（需要 NVIDIA GPU，无需权重）

在配备 CUDA GPU 的机器上运行以下回归测试，验证多层外部事件跨步依赖、真实 miss 补载、padding、请求换序/槽位复用、短/长序列 C4 边界与 root-only 提交（无 GPU 环境将自动 skip）：

```bash
PYTHONPATH=python python -m pytest -q \
  test/registered/cuda_graph/test_oasiskv_async_graph.py \
  test/registered/cuda_graph/test_oasiskv_v4_cuda_graph.py
```
