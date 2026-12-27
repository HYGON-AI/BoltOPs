# Inplace MLA RoPE

```python
from boltops.generic import fused_mla_rope_inplace

q_rot = fused_mla_rope_inplace(
    q, cos, sin, nope_dim, emb_dim,
    cu_seqlens_q=cu_seqlens_q, remove_interleaving=True,
)
```

算子原地旋转 `q` 尾部的 `emb_dim` 个元素，并返回与 `q` 共享存储的张量；前 `nope_dim` 个元素保持不变。Autograd 只计算 `q` 的梯度，反向可能原地改写传入的梯度；如果其他算子仍需要原始值，请传入 `q.clone()` 或独立副本。使用带 Autograd 的封装时，`q` 不能是需要梯度的 leaf tensor；正常训练中的 activation 通常是 non-leaf。

- `q`：SBHD `[S, B, H, nope_dim + emb_dim]`，或 packed THD `[T, H, nope_dim + emb_dim]`，最后一维必须连续。SBHD 必须能 view 成 `[S*B, H, D]`。
- `cos`、`sin`：形状为 `[max_position, 1, 1, emb_dim]` 或 `[max_position, emb_dim]`，dtype 与 `q` 相同，最后一维连续。
- 所有张量必须位于同一 GPU；`emb_dim` 必须是 4 的正整数倍。
- THD 需要连续的 int32 `cu_seqlens_q`，从 0 开始。`cp_rank` 和 `cp_size` 用于 context parallel 的位置映射；若提供连续的 int32 `position_ids[T]`，则使用它替代该映射。
- `remove_interleaving=True` 保持交错布局；`False` 将两部分写入独立半区。`inverse=True` 表示对 `sin` 取反。
- 与 Megatron 原实现一致，目前要求 `rotary_interleaved=False`。

## 调度与 Megatron 接入

BoltOPs 包含 SBHD、CP 和 split output 的通用 Triton 回退路径。对于 BF16 THD、交错输出、旋转宽度 64、`CP=1` 的场景，优化路径按 token 分组而不是按 head 分组；在对齐的 `cu_seqlens_q` 区间（2560–8192 tokens、16–32 个序列、head width 128/256/512）中，前后向均使用 32 tokens / 4 warps。其他单 head 和多 head 回退路径仍保留，未增加架构或 Triton 版本限制。

需要由 Megatron 管理 Autograd 时，直接调用显式前后向接口：

```python
from boltops.generic import mla_rope_bwd_inplace, mla_rope_fwd_inplace

q_rot = mla_rope_fwd_inplace(q, cos, sin, nope_dim, emb_dim, **rope_options)
dq = mla_rope_bwd_inplace(grad, cos, sin, nope_dim, emb_dim, **rope_options)
```

前后向必须使用相同的位置、CP、`inverse` 和 `remove_interleaving` 参数。显式接口不注册自定义 Autograd，反向可能原地改写 `grad`；如果梯度可能被共享，请传入 `grad.clone()`。该接口不替换 KV-split 或 CSA raw/output reconstruction。

## 验证

```bash
pytest -q test/test_generic_mla_rope.py
pytest -q test/test_generic_mla_rope.py --bench -s -m bench
python scripts/run_operator_benchmarks.py --ops mla_rope --backends triton
```

测试覆盖公开前后向、split-layout SBHD、packed THD CP、HIP 上包含 NaN 的 BF16 数值对比、token 边界和非对齐 view。基准测试使用 CUDA Graph，只计 kernel launch，不包含张量分配和 Autograd setup。

BW1100（gfx938、HIP 7.2、PyTorch 2.13.0、Triton 3.7.0）上的代表性结果如下，单位为每次 kernel 的微秒：

| Shape | 方向 | 原始 Megatron | 调优后 Megatron | BoltOPs |
| --- | --- | ---: | ---: | ---: |
| `[4096, 1, 512]` | fwd | 49.574 | 3.366 | 3.249 |
| `[4096, 1, 512]` | bwd | 49.234 | 3.454 | 3.209 |
| `[4096, 64, 128]` | fwd | 47.060 | 45.654 | 45.667 |
| `[4096, 64, 128]` | bwd | 112.781 | 45.691 | 45.636 |
| `[4096, 64, 512]` | fwd | 51.700 | 51.640 | 51.627 |
| `[4096, 64, 512]` | bwd | 115.559 | 51.899 | 51.796 |

13 个 trace launch 的 BF16 数值均在测试容差内，且与调优后的 Megatron 使用相同的 AMDGCN 指令流。其他设备和端到端训练尚未测试。

原始实现：[Megatron-LM `fused_mla_yarn_rope_apply.py`](https://github.com/NVIDIA/Megatron-LM/blob/def813820c15b7f15211fdfb0e8caa14d51677de/megatron/core/fusions/fused_mla_yarn_rope_apply.py)。
