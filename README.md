# vLLM DeepSeek-V4 SM120 Patch 说明

这份文档记录社区 patch 版 vLLM 的构建流程，以及在 RTX 5090 / SM120 + CUDA 12.8 + Ray Serve 上部署 DeepSeek-V4-Flash 时需要注意的配置。

## Patch 来源

直接使用社区 patch 后的 vLLM 仓库：

```text
https://github.com/jasl/vllm/tree/ds4-sm120-preview-dev
```

本次验证时的信息：

```text
branch: ds4-sm120-preview-dev
head:   e5ca77f48 fix: route DeepSeek V4 RoutedExperts through MXFP4 quant
```

不要从原来的本地 `v0.22.0` 仓库构建。这个 patch 不是几个小改动，而是一大批 DeepSeek-V4 / SM120 相关变更，直接 cherry-pick 风险很高。

## Patch 解决了什么

这个 patch 并不是让 CUDA 12.8 原生支持 SM120 DeepGEMM。它真正做的是：把 DeepSeek-V4 在 RTX 5090 上会踩到的 DeepGEMM / CUDA 12.9+ 强依赖路径绕开，用 Triton、TileLang、PyTorch fallback 和自定义 fallback 补齐关键算子。

### 相关提交脉络

这个分支最近的提交基本都围绕 DeepSeek-V4、SM12x、sparse MLA 和 fallback 路径展开。比较关键的提交包括：

```text
e5ca77f48 fix: route DeepSeek V4 RoutedExperts through MXFP4 quant
099b8c25a fix: sync DeepSeek V4 MoE metadata after runner refactor
c51098f38 deepseek-v4: align sparse MLA metadata after upstream split
61820987c deepseek-v4: enable chunked D512 sparse MLA prefill
d19197478 sm12x: restore Triton sparse MLA decode dispatch
ae5e06565 sm12x: restore DeepSeek V4 O-proj FP8 einsum layout
3d49b1ff2 sm12x: skip empty D512 sparse MLA tail blocks
aa8214db7 sm12x: retune D512 sparse MLA split tiles
bdc3c8672 sm12x: enable indexed D512 sparse MLA prefill by default
655e39055 Add chunked SM120 direct MQA top-k fallback
9af29ea32 sm120: keep optimized MHC prenorm path without DeepGEMM
fcf0e51fb Guard SM120 FP4 sparse indexer dependency
3f819df1d Tune SM12x sparse MLA single prefill topk
df02244e9 Stabilize SM12x sparse MLA long prefill
14941ee4e Tune SM120 FP8 MQA logits row tile
fa75317fe sm120: use custom row topk for MQA fallback indices
410947f49 sm120: use Triton MQA logits for direct topk fallback
526b6bec9 Add SM12x sparse MLA direct decode kernels
fbba0b7a2 Wire SM12x sparse MLA into DeepSeek V4
514a81ac5 Route SM12x DeepGEMM fallbacks
4ef25b9a5 Add DeepSeek V4 SM12x fallback ops
d64f4c64c Add portable sparse MLA Triton kernels
```

从提交名也能看出来，这个 patch 的主线不是“修好 DeepGEMM”，而是“给 SM120 加 fallback 并把 DeepSeek-V4 路由到这些 fallback”。

关键变化：

- 增加完整的 DeepSeek-V4 模型实现：

```text
vllm/models/deepseek_v4/
```

- 增加 NVIDIA 路径下的 DeepSeek-V4 FP8/FP4 量化、MLA attention、sparse attention indexer、expert routing、kernel warmup 等逻辑。
- 在 SM120 上放宽 sparse attention indexer 对 DeepGEMM 的强依赖。原来会报：

```text
Sparse Attention Indexer CUDA op requires DeepGEMM to be installed.
```

patch 后，FP8 KV cache 场景可以不强制依赖 DeepGEMM。

- 增加 SM120 fallback 实现，把部分 DeepGEMM 风格接口转到 Triton / PyTorch / 自定义 fallback 代码上。
- 增加 Triton sparse MLA 路径，由 `VLLM_TRITON_MLA_SPARSE` 控制。
- 调整 CUDA arch 构建逻辑，使 CUDA 12.8 可以构建 SM120 相关代码。本次构建使用：

```text
8.9 12.0
```

用于同时覆盖 RTX 4090 和 RTX 5090。

- 增加并使用 breakable CUDA graph 支持。它可以在 attention/custom op 边界打断 CUDA graph capture，避免普通 vLLM Inductor piecewise compile 路径在 SM120 + CUDA 12.8 上不稳定。

最终效果可以理解为：

```text
DeepSeek-V4 模型路径存在
FP8 KV cache 路径可用
SM120 尽量绕开 DeepGEMM 强依赖
sparse MLA 有 Triton fallback
CUDA 12.8 可以编出 wheel
Ray + vLLM 可以用 TP=8, PP=2 跑 16 张 RTX 5090
```

## 和原版 v0.22.0 的关键代码差异

下面是对比原版 vLLM `v0.22.0` 后，和本次 5090 + CUDA 12.8 能跑通最相关的代码变化。

### 1. sparse attention indexer 不再对 SM120 FP8 路径硬依赖 DeepGEMM

原版逻辑在 CUDA 上只要没有 DeepGEMM，就直接报错：

```python
if current_platform.is_cuda() and not has_deep_gemm():
    raise RuntimeError(
        "Sparse Attention Indexer CUDA op requires DeepGEMM to be installed."
    )
```

patch 后改成：

```python
def _sparse_indexer_requires_deep_gemm(use_fp4_cache: bool = False) -> bool:
    if not current_platform.is_cuda():
        return False
    if current_platform.is_device_capability_family(120):
        return use_fp4_cache
    return True

if _sparse_indexer_requires_deep_gemm(use_fp4_cache) and not has_deep_gemm():
    raise RuntimeError(...)
```

含义：

- 非 CUDA 不要求 DeepGEMM。
- CUDA 非 SM120 仍按原逻辑要求 DeepGEMM。
- SM120 上 FP8 KV cache 路径不再要求 DeepGEMM。
- SM120 上 FP4 cache 仍要求 DeepGEMM，因为 FP4-Q indexer 还会走 DeepGEMM 的 fp8/fp4 kernel。

这就是我们必须配置：

```yaml
kv_cache_dtype: fp8
```

的原因之一。

### 2. `vllm/utils/deep_gemm.py` 给 SM120 增加 fallback 路由

原版 `deep_gemm.py` 基本是 lazy import `deep_gemm`，然后把调用转给 DeepGEMM Python 包。没有 DeepGEMM 时就走 `_missing()` 报错。

patch 增加了 SM120 判断，把部分接口转到：

```text
vllm/models/deepseek_v4/nvidia/ops/sm12x_deep_gemm_fallbacks.py
```

新增/修改的关键接口包括：

```python
fp8_fp4_mqa_topk_indices(...)
fp8_fp4_paged_mqa_topk_indices(...)
fp8_fp4_mqa_logits(...)
fp8_fp4_paged_mqa_logits(...)
tf32_hc_prenorm_gemm(...)
```

例如 `fp8_fp4_mqa_logits` 里新增：

```python
if current_platform.is_device_capability_family(120) and q[1] is None:
    return _fp8_mqa_logits_sm12x(...)
```

`fp8_fp4_paged_mqa_logits` 里新增：

```python
if current_platform.is_device_capability_family(120) and q[1] is None:
    return _fp8_paged_mqa_logits_sm12x(...)
```

`tf32_hc_prenorm_gemm` 里新增：

```python
if current_platform.is_device_capability_family(120):
    return _tf32_hc_prenorm_gemm_sm12x(...)
```

这里的 `q[1] is None` 表示 FP8 Q 路径；如果是 FP4 Q，就不会走这条 SM120 fallback。

### 3. `sm12x_deep_gemm_fallbacks.py` 具体补了哪些 fallback

新增文件：

```text
vllm/models/deepseek_v4/nvidia/ops/sm12x_deep_gemm_fallbacks.py
```

它的作用是给 DeepGEMM-only 接口提供 SM12x fallback。主要实现：

- FP8 MQA logits 的 PyTorch reference 路径。
- FP8 MQA logits 的 Triton 路径。
- 直接写 top-k indices，避免 materialize 完整 logits。
- paged MQA logits 的 Triton/PyTorch fallback。
- paged MQA direct top-k fallback。
- TF32 HC prenorm GEMM fallback。

其中 direct top-k 很关键：长上下文时如果先生成完整 logits，再 top-k，会产生很大的临时 tensor。patch 通过 chunked top-k 的方式降低内存压力：

```text
_SM120_MQA_TRITON_CHUNKED_TOPK_CHUNK_SIZE = 32768
_SM120_PAGED_MQA_TOPK_CHUNK_SIZE = 8192
```

这就是 “绕开 DeepGEMM” 的具体含义：不是所有功能都变成普通 PyTorch 慢路径，而是优先走 Triton，形状不满足时才退到 PyTorch reference。

### 4. 新增 SM120 MQA Triton kernel

新增文件：

```text
vllm/models/deepseek_v4/nvidia/ops/sm12x_mqa.py
```

里面实现了：

```python
fp8_mqa_logits_triton(...)
fp8_paged_mqa_logits_triton(...)
```

这些 Triton kernel 处理 FP8 Q/K、scale、weights、sequence mask 等逻辑。`sm12x_deep_gemm_fallbacks.py` 会优先调用这些 kernel。

简化理解：

```text
原版: DeepSeek-V4 sparse indexer -> DeepGEMM MQA logits/top-k
patch: DeepSeek-V4 sparse indexer -> SM120 Triton MQA logits/top-k fallback
```

### 5. DeepSeek-V4 sparse MLA 接入 Triton fallback

原版 DeepSeek-V4 的 sparse MLA 主要依赖 FlashMLA / FlashInfer / DeepGEMM 相关路径。patch 大幅修改：

```text
vllm/models/deepseek_v4/nvidia/flashmla.py
vllm/v1/attention/backends/mla/sparse_mla_env.py
vllm/v1/attention/backends/mla/sparse_mla_kernels.py
```

新增环境控制：

```python
VLLM_TRITON_MLA_SPARSE
VLLM_TRITON_MLA_SPARSE_TOPK_CHUNK_SIZE
VLLM_TRITON_MLA_SPARSE_QUERY_CHUNK_SIZE
VLLM_TRITON_MLA_SPARSE_HEAD_BLOCK_SIZE
VLLM_TRITON_MLA_SPARSE_MATMUL_DECODE
```

`sparse_mla_env.py` 的逻辑：

```python
if VLLM_TRITON_MLA_SPARSE is explicitly set:
    use that value
else:
    enable automatically on SM120
```

也就是 SM120 上默认倾向启用 Triton sparse MLA。我们线上显式设置：

```bash
VLLM_TRITON_MLA_SPARSE=1
```

是为了避免不同节点或不同初始化时机导致行为不一致。

### 6. sparse MLA prefill/decode 具体走法

patch 在 `deepseek_v4/nvidia/flashmla.py` 里新增了 Triton sparse MLA decode 和 prefill 路径：

```python
_forward_sparse_mla_swa_decode_triton(...)
_forward_sparse_mla_compressed_decode_triton(...)
_forward_sparse_mla_prefill_triton(...)
```

decode 时根据 `is_triton_sparse_mla_enabled(q.device)` 判断，如果启用，就走 Triton sparse MLA：

```python
if is_triton_sparse_mla_enabled(q.device):
    if swa_only:
        _forward_sparse_mla_swa_decode_triton(...)
    elif compress_ratio in (4, 128):
        _forward_sparse_mla_compressed_decode_triton(...)
```

prefill 时按 query chunk 和 top-k chunk 分块：

```python
query_chunk_size = triton_sparse_mla_query_chunk_size()
topk_chunk_size = triton_sparse_mla_prefill_topk_chunk_size(...)
```

并且针对 DeepSeek-V4 的 `head_dim == 512` 路径增加 indexed D512 split/chunked prefill：

```text
VLLM_DEEPSEEK_V4_INDEXED_D512_SPLIT_PREFILL=1
VLLM_DEEPSEEK_V4_INDEXED_D512_CHUNKED_PREFILL=1
```

这解释了为什么我们建议先用保守配置：

```bash
VLLM_TRITON_MLA_SPARSE_TOPK_CHUNK_SIZE=256
VLLM_TRITON_MLA_SPARSE_QUERY_CHUNK_SIZE=128
```

它减少长上下文和多请求 prefill 时的临时 workspace 压力。

### 7. breakable CUDA graph 规避 compile/cudagraph 冲突

patch 修改了：

```text
vllm/config/vllm.py
vllm/compilation/breakable_cudagraph.py
```

DeepSeek-V4 在 SM120 上会自动倾向启用：

```bash
VLLM_USE_BREAKABLE_CUDAGRAPH=1
```

代码里有类似逻辑：

```python
if DeepSeek-V4 and not SM121:
    os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1"

if envs.VLLM_USE_BREAKABLE_CUDAGRAPH:
    self.compilation_config.mode = CompilationMode.NONE
```

breakable CUDA graph 的作用是：在 CUDA graph capture 过程中遇到 attention / custom op 时，可以结束当前 graph segment，eager 执行该 op，再开始新的 graph segment。

这对 DeepSeek-V4 + SM120 很关键，因为普通的 vLLM Inductor piecewise compile 路径在这条组合上容易不稳定。我们线上显式设置：

```bash
VLLM_USE_BREAKABLE_CUDAGRAPH=1
```

是为了确保 Ray worker 进程里所有 vLLM 初始化都读取到一致配置。

### 8. CUDA 12.8 下的 SM120 编译适配

patch 修改了 `CMakeLists.txt` 的架构选择。关键点是：

```text
CUDA >= 13.0: 使用 12.0f
CUDA < 13.0: 使用 12.0a / 12.1a
```

例如 Marlin / BF16 / FP8 相关 arch 选择都加了 CUDA 版本分支：

```text
CUDA 13+: 8.0+PTX;12.0f
CUDA 12.8: 8.0+PTX;12.0a;12.1a
```

这就是为什么我们构建时使用：

```bash
--build-arg CUDA_VERSION=12.8.1
--build-arg torch_cuda_arch_list='8.9 12.0'
```

能编出可用于 4090/5090 的 wheel。

### 9. 原版和 patch 的运行路径差异总结

原版在 5090 + CUDA 12.8 上大致会这样失败：

```text
DeepSeek-V4 sparse MLA
  -> sparse attention indexer
  -> DeepGEMM MQA / paged MQA / top-k
  -> CUDA 12.8 + SM120 DeepGEMM 不可用
  -> RuntimeError
```

patch 后变成：

```text
DeepSeek-V4 sparse MLA
  -> SM120 FP8 KV cache path
  -> sparse indexer 不强制 DeepGEMM
  -> MQA logits/top-k 走 sm12x Triton/PyTorch fallback
  -> sparse MLA decode/prefill 走 Triton sparse MLA
  -> breakable cudagraph 避免 compile/cudagraph 冲突
  -> 能在 16 张 5090 上启动
```

所以这条路线的关键前提是：

```text
RTX 5090 / SM120
CUDA 12.8
kv_cache_dtype=fp8
VLLM_TRITON_MLA_SPARSE=1
VLLM_USE_BREAKABLE_CUDAGRAPH=1
```

## 必要运行配置

DeepSeek-V4-Flash 当前必须使用 FP8 KV cache：

```yaml
kv_cache_dtype: fp8
```

推荐环境变量：

```bash
VLLM_USE_BREAKABLE_CUDAGRAPH=1
VLLM_USE_FLASHINFER_SAMPLER=0
VLLM_TRITON_MLA_SPARSE=1
VLLM_TRITON_MLA_SPARSE_TOPK_CHUNK_SIZE=256
VLLM_TRITON_MLA_SPARSE_QUERY_CHUNK_SIZE=128
```

说明：

- `VLLM_USE_BREAKABLE_CUDAGRAPH=1` 很重要。没有它时，容易出现 `cudagraph_mode=FULL_AND_PIECEWISE` 但 `compilation_mode=NONE` 的组合冲突。
- `VLLM_USE_FLASHINFER_SAMPLER=0` 关闭 FlashInfer top-k/top-p sampler，使用 vLLM native sampler，避免 SM120 上 FlashInfer sampler 支持不完整导致的问题。
- `VLLM_TRITON_MLA_SPARSE=1` 强制启用这个 patch 新增的 Triton sparse MLA 路径。
- `TOPK_CHUNK_SIZE=256` 和 `QUERY_CHUNK_SIZE=128` 是偏保守的稳定配置。服务稳定后，可以测试 `512/256` 观察吞吐是否更好。

## Ray Serve 部署注意事项

两台机器、每台 8 张 5090 时，推荐：

```yaml
tensor_parallel_size: 8
pipeline_parallel_size: 2
```

也就是：

```text
world_size = TP * PP = 16
```

每个 vLLM replica 会吃满 16 张 GPU。部署时不能让 Ray Serve 同时启动第二个 replica，否则一定调度不上。

如果 `serve status` 看到：

```text
RUNNING: 1
STARTING: 1
```

说明当前已有一个 16-GPU replica 正在运行，另一个新 replica 因为没有额外 16 张 GPU 会一直 pending。这通常发生在 rolling update 或更新同名 deployment 时。

处理方式：

```bash
serve shutdown -y
```

等 `ray status` 里 GPU 释放后再重新部署。

deployment 配置固定一个副本：

```yaml
deployment_config:
  num_replicas: 1
```

或者 autoscaling 也固定为 1：

```yaml
deployment_config:
  autoscaling_config:
    min_replicas: 1
    max_replicas: 1
    initial_replicas: 1
```

一个正常的 16-GPU vLLM replica 会申请这样的 placement group：

```text
{"CPU": 1.0, "GPU": 1.0}, {"GPU": 1.0} * 15
```

这是正常现象。

