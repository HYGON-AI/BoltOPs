# MoE 索引转 Multihot

```python
from boltops.generic import fused_indices_to_multihot

routing_map, probs_in_multihot = fused_indices_to_multihot(
    indices, probs_indices, num_of_local_experts
)
```

- `indices` 和 `probs_indices` 是当前 GPU 上连续的 `[M, topk]` 张量。
  `indices` 保存 int32 或 int64 的 local expert ID，`-1` 表示被丢弃的 slot。
- 每个 token 内的有效 ID 必须唯一；重复有效 ID 与 Megatron 原始 scatter 实现一样不受支持。
- 两个输出均为 `[M, num_of_local_experts]`：分别是 bool 路由掩码和与输入概率相同 dtype 的概率张量。未选中的 expert 对应 `False` 和 0。
- Autograd 会把概率梯度恢复到原始 slot，被丢弃的 slot 梯度为 0；ID 和路由掩码不参与求导。

当 `num_of_local_experts=32`、`topk=6` 且 `M>=512` 时，前向每个 program 处理 32 行，并保存 int8 的 slot-to-expert 映射，替代 dense int32 的 expert-to-slot 映射（每个 token 由 128 字节降到 6 字节）。反向直接 gather，每个输出只写一次，每个 program 处理 512 个 slot。其他尺寸回退到原始的逐行 Triton 实现。

当前配置在 BW1100/gfx938 上调优，使用 BW1300 的尺寸采样；尚未在 BW1300 硬件上验证。

需要由调用方管理 Autograd 时，使用显式接口：

```python
from boltops.generic import indices_to_multihot_bwd, indices_to_multihot_fwd

mask, probs, route_map = indices_to_multihot_fwd(
    indices, probs_indices, num_of_local_experts
)
grad_probs = indices_to_multihot_bwd(
    grad_multihot_probs, route_map, indices.shape[1]
)
```

显式接口不注册 Autograd。`route_map` 只能作为不透明对象传递，不能重新解释、转换 dtype 或修改。反向输入梯度的 shape、dtype 和 device 必须与 `probs` 一致。
`fused_indices_to_multihot` 仍是兼容 Autograd 的封装接口。

```bash
pytest -q test/test_generic_indices_converter.py
pytest -q test/test_generic_indices_converter.py --bench -s
```

## 相对原始 Megatron Triton 实现的性能

测试环境：BW1100（gfx938）、DTK 26.10 / HIP 7.2、Python 3.12.9、PyTorch 2.13.0、Triton 3.7.0。使用相同的合成唯一 expert ID、32 个 local experts、`topk=6` 和 FP32 概率。CUDA Graph 计时，8 次预热、每次 replay 128 次调用，15 轮交替 A/B 取中位数；反向计时不包含前向和 Python 开销。

| Token 数 | 方向 | 原始实现 (µs) | BoltOPs (µs) | 加速比 |
| ---: | --- | ---: | ---: | ---: |
| 10,122 | fwd | 40.91 | 3.94 | 10.38× |
| 10,122 | bwd | 48.13 | 12.22 | 3.94× |
| 18,015 | fwd | 71.43 | 5.24 | 13.63× |
| 18,015 | bwd | 80.69 | 18.49 | 4.36× |
| 31,111 | fwd | 122.01 | 7.48 | 16.31× |
| 31,111 | bwd | 127.10 | 14.30 | 8.89× |

原始实现：[Megatron-LM `fused_indices_converter.py`](https://github.com/NVIDIA/Megatron-LM/blob/def813820c15b7f15211fdfb0e8caa14d51677de/megatron/core/fusions/fused_indices_converter.py)。
