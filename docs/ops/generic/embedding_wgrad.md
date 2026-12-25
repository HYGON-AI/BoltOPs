# Embedding 权重梯度累加

`boltops.generic` 提供与 Megatron-LM
`megatron.core.fusions.fused_embedding_wgrad` 相同的两个入口：

```python
import torch

from boltops.generic import accumulate_embedding_wgrad, can_accumulate_embedding_wgrad

if can_accumulate_embedding_wgrad(ids, grad, main_grad):
    accumulate_embedding_wgrad(ids, grad, main_grad)
else:
    main_grad.add_(torch.ops.aten.embedding_dense_backward(
        grad, ids, main_grad.shape[0], -1, False
    ))
```

Megatron 只需在 `EmbeddingWithGradAccumulationFusion.backward` 中替换这两个符号的导入，并保留原有 dense fallback 和 `grad_added_to_main_grad` 逻辑。BoltOPs 为可选依赖，导入失败时回退到 Megatron 原实现。

## 接口约束

- `ids` 为 int32 或 int64 token index；`grad` 的 shape 为 `[*ids.shape, hidden]`；`main_grad` 的 shape 为 `[num_embeddings, hidden]`，列方向连续。
- `grad` 和 `main_grad` 支持 BF16、FP32。
- token ID 必须有效，且所有张量位于同一 GPU。只有 `can_accumulate_embedding_wgrad` 返回 `True` 时才调用累加接口。
- 算子原地更新 `main_grad`，返回 `None`；未引用的行保持不变。
- 支持范围和边界条件与 Megatron 原实现一致，包括 token 数 3073–8192、packed-key 上限和 Triton 版本要求；Triton 不可用时返回 `False`。

## 调度与验证

在 token 数 3073–8192、hidden size 4096、BF16 `grad`、FP32 `main_grad` 的范围内，优化路径使用 packed run metadata、16-warp sort、完整宽度的 partial tile，以及 GPU 侧的长 run 分发。其他支持的尺寸和 dtype 使用原始 Triton 路径。

当前配置在 BW1100/gfx938 上调优，未在 BW1300 或 NVIDIA 硬件上验证。

```bash
pytest -q test/test_generic_embedding_wgrad.py
pytest -q test/test_generic_embedding_wgrad.py --bench -s
```

基准测试覆盖三个 kernel，使用 4096 tokens、hidden size 4096、129280 行 vocabulary 和合成 ID 重复。

## 相对原始 Megatron Triton 实现的性能

测试环境：BW1100（gfx938）、DTK 26.10 / HIP 7.2、Python 3.12.9、PyTorch 2.13.0、Triton 3.7.0。使用相同的 ID、BF16 `grad` 和 FP32 `main_grad`。CUDA Graph 计时，8 次预热、每次 replay 128 次调用，15 轮交替 A/B 取中位数。时间包含 sort、partial sums 和 long-run sums 三个 kernel，不包含 Python 开销、embedding forward 和 dense fallback。

| 合成 long run 数 | 原始实现 (µs) | BoltOPs (µs) | 加速比 |
| ---: | ---: | ---: | ---: |
| 4 | 189.04 | 137.61 | 1.37× |
| 32 | 178.57 | 129.43 | 1.38× |

原始实现：[Megatron-LM `fused_embedding_wgrad.py`](https://github.com/NVIDIA/Megatron-LM/blob/a747c1bf6a61ea9d0395ee8c33791f542bd947f6/megatron/core/fusions/fused_embedding_wgrad.py)。
