# Adaptive DHiSparse (`DHisparse` 分支)

本分支基于论文 [Adaptive DHiSparse: Speculative Decoding over a Load-Adaptive KV Hierarchy (arXiv:2610.13708)](https://arxiv.org/pdf/2610.13708)，在 SGLang 的 HiSparse 分级稀疏 KV 框架上实现了**负载自适应常驻管理**与**投机解码多 Query 联合验证**，面向本仓库当前支持的 **DeepSeek-V4-Flash**（C4 压缩稀疏注意力 + DSpark 投机解码）。

---

## 1. 论文方案简介

在长上下文推理场景下，全量 HBM 常驻 KV 会早于算力饱和耗尽显存，从而限制并发；而传统的固定预算 HiSparse 虽然将历史 KV 卸载到主机内存（Pinned Host DRAM）并按需取回 Top-$k$ 行，但存在两个限制：
1. **固定 GPU 热缓存无法随负载自适应**：低负载时仍有大量空闲 HBM 却持续触发主机搬运，高负载时放大固定预算又会挤占可并发会话数。
2. **不支持草稿模型投机解码（如 DSpark）**：投机验证需要同时处理一个 block 内多条 query 的 Top-$k$ 稀疏选择，其并集可能超出单 query 热缓存，同时还需要管理验证期间的临时写入与接受前缀提交。

Adaptive DHiSparse 围绕三部分设计解决上述问题：

### 1.1 负载自适应常驻（Load-Adaptive Residency）
- **必需工作集与可选历史分离**：为每个已准入请求固定保留必需的 **hot cache**（容量 $B$）、**mutable tail**（新生成及未对齐边界行）和验证 **staging**，这部分存储永不借出；额外空闲的 GPU KV 页用作**可选历史区（Optional History）**，只保存导入历史的完整页。
- **动态容量约束**：在总池容量 $M$ 下维护
  $$M_{\mathrm{req}}(\tau) + M_{\mathrm{opt}}(\tau) + M_{\mathrm{res}} \le M$$
  其中 $M_{\mathrm{req}}$ 为必需分配，$M_{\mathrm{opt}}$ 为可选历史，$M_{\mathrm{res}}$ 为准入预留页（`admission_reserve_pages`）。
- **Resident-First 准入、按请求回收与轮转回填**：
  - **准入**：HBM 充裕时直接保留导入历史的完整 GPU 页，延迟主机备份（resident-first），仅同步备份末尾未对齐的边界行。
  - **回收**：新请求准入或必需分配出现 $\Delta$ 页缺口时，按顺序整请求回收可选历史，直到释放页数覆盖 $\Delta$；回收前确保已备份到 host 且历史 attention 读者执行完毕。
  - **回填**：当有请求退出释放空闲页时，按有限步长（`refill_pages_per_step`）轮转将 host 历史异步拷回 GPU，拷贝事件完成后再发布到 ready 映射表，保证任意时刻每条历史行要么已在 GPU 就绪，要么在 host 有完整备份。

### 1.2 感知常驻的联合解析与投机验证（Residency-Aware Resolution & Verification）
- **分级查找顺序**：解析器对选中的逻辑位置依次查找：
  1. `tail` 与已就绪的 `optional history`（直接命中）；
  2. 有界 `hot cache`（扫描代价仅与固定大小 $B$ 有关，与常驻历史总长度无关；若全部行在步骤 1 直接命中，则跳过 hot 哈希构建）；
  3. 其余未命中行从 host DRAM 搬运回 GPU。
- **多 Query Union 去重与因果边界保持**：在投机验证中，对同一请求、同一 KV 源的 $K_r$ 条 query（包含 anchor 与草稿 token），将所有选择取并集 $\mathcal{U}_r = \bigcup_{j=0}^{K_r-1} \mathcal{S}_{r,j}$，缺失集合 $\mathcal{D}_r = \mathcal{U}_r \setminus \mathcal{R}_r$ 按唯一逻辑行去重后**每行仅从 host 搬运一次**，再将物理地址按每条 query 原有的 Top-$k$ 顺序和各自可见因果边界 $\mathcal{V}_{r,j}$ 写回输出表。
- **接受前缀事务提交**：验证结束后，仅将 anchor 与被接受的 $A_r$ 个草稿 token 对应的已完整压缩行（对于压缩比 $m=4$ 的 C4 层，即 $\lfloor n_r / 4 \rfloor \le s < \lfloor (n_r + 1 + A_r) / 4 \rfloor$）提交为不可变历史并备份至 host，丢弃被拒绝的临时行。

### 1.3 有界投机存储与跨层复用（Bounded Verification Staging）
- 当多 query 选择的并集超过 hot cache 容量 $B$ 时，将无法原地容纳的缺失行写入独立的 **Verification Staging Arena**，容量按最大验证宽度预算：
  $$M_{\mathrm{stage}} = \chi \cdot N \cdot K_{\max} \cdot k \cdot d_{\mathrm{KV}}$$
  其中 $\chi$ 为同时活跃的物理源（arena）数量，$N$ 为每卡请求槽位数。
- 当前层组的所有 attention 读者完成、且待保留行被 promote（复制回稳定的 hot cache 物理槽位）后，arena 即可复用于后续层组，在不改变注意力数值输入和投机接受分布的前提下大幅压低每会话显存占用。

---

## 2. 本分支在 DeepSeek-V4-Flash 上的实现

DeepSeek-V4-Flash 在本仓库中使用混合 SWA + C4/C128 压缩稀疏注意力架构，HiSparse 仅卸载 **C4 压缩 KV 池**（每 4 个 token 打包为 1 条 C4 行，每页 64 条、每条 576B value + 8B scale，共 584B；`c4_indexer` 和 C128 KV 保留在 GPU 上），投机解码采用 **DSpark**。

### 2.1 执行数据流

```text
[Prefill / 准入]
  admit_request_into_staging()
    └─ AdaptiveHiSparse.admit_resident()
         ├─ 分配必需的 hot + tail 槽位（不足时触发 ResidencyManager.reclaim()）
         ├─ 仅同步备份末尾 boundary 行，保留完整历史页到 Optional History
         └─ 注册到 ResidencyManager 并发布 optional_locs

[每步 Decode / DSpark Verify]
  1. ModelRunner -> HiSparseCoordinator.begin_forward_batch()
       └─ AdaptiveHiSparse.begin_forward() -> ResidencyManager.refill()（空闲页轮转异步回填并 poll 发布）
  2. DSparkWorkerV2（验证前）
       └─ prepare_dspark_verify_window()：为当前验证窗口建立 C4 临时写入事务映射
  3. 逐层 Forward（DeepSeek-V4 C4 层）
       ├─ dsv4/indexer.py -> swap_in_selected_pages[_spec]()
       │    └─ AdaptiveHiSparse.resolve() -> dhisparse_plan_kernel + dhisparse_copy_kernel(PACKED=true)
       │         ├─ 依次查找 tail / optional_locs / hot cache，去重拷贝 host miss 到共享 staging arena
       │         └─ 输出与普通 KV 共享基址的统一物理索引（staging 通过 staging_offset 寻址）
       ├─ DeepseekV4AttnBackend.forward() 执行稀疏注意力
       └─ @finish_dhisparse_attention -> AdaptiveHiSparse.finish_layer()
            └─ dhisparse_promote(PACKED=true)：将 staging 中新引入的行写回稳定 hot 槽位并更新 LRU age
  4. DSparkWorkerV2（验证后）
       ├─ 正常结束：commit_dspark_verify_window(commit_lens) 仅提交已接受前缀新完成的 C4 行并异步备份至 host
       └─ 异常路径：rollback_dspark_verify_window() + abort_forward() 恢复全局 C4 映射与临时元数据
```

### 2.2 核心代码模块索引

| 模块 | 路径 | 职责说明 |
| --- | --- | --- |
| 配置与策略解析 | `python/sglang/srt/mem_cache/sparsity/factory.py` | 解析 `--hisparse-config` 中的 `adaptive`、`resident_first`、`admission_reserve_pages`、`refill_pages_per_step`，并将 adaptive 模式下的 DSpark hot buffer 默认保持为 `2 * effective_top_k` |
| 控制面与几何布局 | `python/sglang/srt/mem_cache/dhisparse.py` | 实现 `DHiSparseConfig`、`VerificationLayout`（staging/metadata 预算扣减）、`allocate_payload_slab`（单块 slab 拼接各层 owned 页与尾部共享 staging arena）、`ResidencyManager` 与 `RequiredPageAllocator` |
| DeepSeek-V4 C4 显存池与预算 | `python/sglang/srt/mem_cache/kv_cache_configurator.py`<br>`python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` | 按 C4 页大小（`pool_page_size // 4`）构建 `VerificationLayout`，在 `HiSparseC4DevicePool` 中分配共享 staging slab 并向 RDMA/外部暴露正确的 owned 长度 |
| 自适应协调器 | `python/sglang/srt/managers/dhisparse_coordinator.py`<br>`python/sglang/srt/managers/hisparse_coordinator.py` | `AdaptiveHiSparse` 管理 `optional_locs`、`ages`/`epochs`、arena workspace、`admit_resident`、`begin_forward`、`resolve`、`finish_layer` 与 `release`；复用并扩展 `HiSparseCoordinator` 的 C4 事务逻辑 |
| CUDA 联合解析与 Promote 内核 | `python/sglang/kernels/jit/csrc/dhisparse.cuh`<br>`python/sglang/kernels/ops/kvcache/dhisparse.py` | JIT 编译的 `dhisparse_plan_kernel` 与 `dhisparse_copy_kernel`（`PACKED=true` 对应 `Dsv4PagedKVTransferPolicy`，按 576B value + 8B scale 字节一致搬运）；同时提供 CPU 等价参考实现便于无卡单测 |
| 注意力后端与 DSpark 接入 | `python/sglang/srt/layers/attention/dsv4/indexer.py`<br>`python/sglang/srt/layers/attention/deepseek_v4_backend.py`<br>`python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py` | 路由 decode/verify Top-$k$ 到自适应解析器，通过 `@finish_dhisparse_attention` 触发层后 promote，并完成 DSpark 验证窗口的事务准备、提交与异常回滚 |

---

## 3. 配置与启动方式（DeepSeek-V4-Flash）

### 3.1 参数说明

启用 `--enable-hisparse` 时，必须同时传入 `--disable-radix-cache`，且 **`adaptive` 默认为 `true`**。通过 `--hisparse-config` 传入 JSON 配置：

```json
{
  "adaptive": true,
  "device_buffer_size": 4096,
  "host_to_device_ratio": 4,
  "resident_first": true,
  "admission_reserve_pages": 1,
  "refill_pages_per_step": 16
}
```

关键字段说明：
- `adaptive`（bool，默认 `true`）：开启 Adaptive DHiSparse；设为 `false` 可回退到原有固定缓冲 HiSparse 路径以便对比。
- `device_buffer_size`（int，单位为 **C4 entry**，须为 C4 页大小 `64` 的整数倍）：每请求保留的 hot cache 行数。DeepSeek-V4-Flash 使用模型配置中的 `index_topk` 作为有效 `top_k`，省略 `device_buffer_size` 时 DSpark 下默认为 `2 * effective_top_k`（不受验证宽度倍数放大，溢出由 staging arena 承担）。
- `host_to_device_ratio`（int，默认 `2`）：Pinned Host KV 池相对 Device C4 池的容量倍数，长上下文高并发场景需按目标上下文长度和并发数相应调大（例如 `4` 或更高）。
- `resident_first`（bool，默认 `true`）：本地 prefill 准入时优先保留完整历史在 GPU 并延迟 host 备份。
- `admission_reserve_pages`（int，默认 `1`）：为新请求准入预留的最小空闲页数（回填不会侵占该预留区）。
- `refill_pages_per_step`（int，默认 `16`）：每次前向步骤前轮转回填到可选历史区的最大页数。

> 注意：adaptive 模式下不可同时启用 `force_h2d_each_step: true` 或命名预测 `prefetcher`；当前 CUDA resolver 需在 NVIDIA GPU 上运行。

### 3.2 DeepSeek-V4-Flash 参考启动命令

**1）非投机基线（Adaptive HiSparse，用于先验证基础正确性）：**

```bash
SGLANG_DSV4_FP4_EXPERTS=0 \
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024 \
python3 -m sglang.launch_server \
  --model-path <DEEPSEEK_V4_FLASH_MODEL_PATH> \
  --trust-remote-code \
  --tp 8 \
  --disable-radix-cache \
  --enable-hisparse \
  --hisparse-config '{"adaptive": true, "device_buffer_size": 4096, "host_to_device_ratio": 4, "resident_first": true, "admission_reserve_pages": 1, "refill_pages_per_step": 16}' \
  --max-running-requests 64 \
  --mem-fraction-static 0.85 \
  --host 0.0.0.0 --port 30000
```

**2）搭配 DSpark 投机解码（Adaptive DHiSparse）：**

```bash
SGLANG_DSV4_FP4_EXPERTS=0 \
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024 \
python3 -m sglang.launch_server \
  --model-path <DEEPSEEK_V4_FLASH_MODEL_PATH> \
  --trust-remote-code \
  --tp 8 \
  --speculative-algorithm DSPARK \
  --disable-radix-cache \
  --enable-hisparse \
  --hisparse-config '{"adaptive": true, "device_buffer_size": 4096, "host_to_device_ratio": 4, "resident_first": true, "admission_reserve_pages": 1, "refill_pages_per_step": 16}' \
  --max-running-requests 64 \
  --mem-fraction-static 0.85 \
  --host 0.0.0.0 --port 30000
```

> 建议调试顺序：先加上 `--disable-cuda-graph` 和较小的 `--max-running-requests`（如 `8`）验证端到端生成与 DSpark 接受率，确认无误后再移除 `--disable-cuda-graph` 并调大并发数进行压测。若初始化报 `DHiSparse required hot/tail/staging/metadata exceed the KV budget`，请调小 `--max-running-requests` 或 `device_buffer_size`。

---

## 4. 测试指南

### 4.1 CPU 单元测试（无需 GPU）

运行 DHiSparse 核心控制面、多 query union/overflow、回收/回填顺序、事务回滚以及 DeepSeek-V4 HiSparse/DSpark 回归测试：

```bash
PYTHONPATH=python python3 -m pytest -q \
  test/registered/unit/mem_cache/test_dhisparse.py \
  test/registered/unit/managers/test_dhisparse_transactions.py \
  test/registered/unit/managers/test_hisparse_dspark.py \
  test/registered/unit/mem_cache/test_hisparse_spec_swapin.py \
  test/registered/unit/mem_cache/test_hisparse_allocator.py \
  test/registered/unit/model_executor/test_hisparse_pool_configurator.py
```

测试覆盖点：
- `test_dhisparse.py`：union 去重、多 query 因果边界、staging 溢出与 promote 后覆盖安全性、跨层组 arena 复用隔离、`ResidencyManager` 的准入预留 / 整请求回收 / 备份先于释放 / 拷贝完成后发布 ready map。
- `test_hisparse_dspark.py`：DeepSeek-V4 C4 对齐边界事务、部分接受前缀提交、全拒绝/异常回滚与 CUDA Graph 静态元数据结构。

### 4.2 NVIDIA GPU 内核与 CUDA Graph 测试

在配备 NVIDIA GPU 的环境中，运行 JIT CUDA kernel 的字节级一致性与 CUDA Graph replay 测试（覆盖 `packed=True` 的 DSv4 C4 584B 布局与 `capture=False/True`）：

```bash
PYTHONPATH=python python3 -m pytest -q \
  test/registered/kernels/ops/kvcache/test_dhisparse_cuda.py \
  test/registered/kernels/ops/kvcache/test_hisparse_spec.py
```

验证内容包括：
- 非单调请求槽位、padding 请求隔离、重复与越界 Top-$k$ 过滤；
- DSv4 C4 打包页（576B value + 8B scale）的逐字节精确一致（`rtol=0, atol=0`）；
- `promote` 之后覆写共享 staging arena 不破坏已提升的 hot 槽位数据；
- `torch.cuda.CUDAGraph` 捕获与多次不同选择输入下的 replay 正确性。

### 4.3 DeepSeek-V4-Flash 端到端验证与基准对比

1. **正确性验证（Greedy 对齐）**：
   - 使用固定随机种子和 `temperature=0` 的长上下文请求（如 16K–64K+），分别对比：
     - 全量常驻（不加 `--enable-hisparse`）
     - 传统 HiSparse（`--enable-hisparse --hisparse-config '{"adaptive": false, ...}'`）
     - Adaptive HiSparse / Adaptive DHiSparse（`adaptive: true`，分别在 `--disable-cuda-graph` 与默认 CUDA Graph 下）
   - 检查生成 token 序列以及 DSpark 平均接受长度是否一致。
2. **并发与负载自适应验证**：
   - 使用 SGLang `bench_serving`（如 `python3 -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port 30000 --dataset-name random --random-input-len 32768 --random-output-len 1024 --max-concurrency <C> --num-prompts <N>`）阶梯扫并发 $C$（如 `4, 16, 64, 128`）。
   - 对比输出吞吐（tokens/s）、TTFT、TPOT、GPU KV 池占用及高并发下的内存回收/回填稳定性。
