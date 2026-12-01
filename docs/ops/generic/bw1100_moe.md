# BW1100 MoE operators

The public entry points are under `boltops.generic`. The current target is BW1100 (`gfx938`) with Hygon Triton and HIP PyTorch.
The signatures follow the LightOp integration. These are individual routing and GEMM stages with caller-supplied routing metadata. `boltops.fused_moe.fused_experts` exposes a separate whole-layer interface.

| API | Supported inputs and outputs |
| --- | --- |
| `moe_init_routing` | BF16 tokens `[tokens, H]`, integer top-k expert IDs `[tokens, topk]`, and the number of experts visible to the device. Returns expert-contiguous rows, source token indices, per-expert counts, and sorted expert IDs. With `quantize_fp8=True`, the rows are E4M3FN and a fifth output contains one FP32 scale per routed row. All-zero tokens emit zero codes and a zero scale. |
| `build_src_to_dst` | Integer `[tokens, topk]` expert IDs. Returns a flat source-slot to destination-row mapping for stable expert order. |
| `moe_finalize_routing` | Routed BF16 or E4M3FN rows `[tokens * topk, H]`, FP32 per-row scales for FP8, routing weights `[tokens, topk]`, and the flat source-to-destination mapping. Accepts optional `[experts, H]` bias with expert IDs and up to two `[tokens, H]` residuals. Returns `[tokens, H]` BF16. |
| `group_matmul_gelu_quant` | BF16 activations `[M, K]`, weights `[E, K, N]`, and counts `[E]` summing to `M`. Runs grouped GEMM, GELU, and per-row INT8 quantization. Returns `[M, N]` INT8 codes and `[M]` FP32 scales. `1 <= N <= 4096`. |
| `group_matmul_gelu_quant_fp8` / `group_matmul_gelu_quant_int8` | E4M3FN or signed INT8 activations and weights in the same layout, FP32 input scales `[M]` and `[E, N]`, and counts `[E]`. The two K dimensions must match and K must be a multiple of 64. N must be a multiple of 128 within the same limit. |

Rows of GMM inputs are contiguous by expert. For FR, the mapping must point to the corresponding expert output rows, and IDs used for bias indexing must be local to the device.

```python
import torch
from boltops.generic import build_src_to_dst, moe_finalize_routing, moe_init_routing

x = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
ids = torch.tensor([[1, 0], [1, 0], [0, 1], [1, 0]], device=x.device)
grouped, row_ids, counts, expert_ids = moe_init_routing(x, ids, 2)
weights = torch.full(ids.shape, 0.5, device=x.device)
output = moe_finalize_routing("bf16", grouped, None, weights, build_src_to_dst(ids))
```

Run the following correctness and timing commands on one BW1100.

```bash
python -m pytest -q test/test_generic_moe_finalize_routing.py test/test_generic_moe_init_routing.py test/test_generic_group_matmul_gelu_quant.py
python scripts/run_operator_benchmarks.py --ops moe_finalize_routing moe_init_routing group_matmul_gelu_quant --backends triton --gpus 0
```

Correctness coverage includes routing assignments, empty inputs, FP8 bias and residual combinations, FP8 quantization scales, and GMM grouped accumulation and input-layout checks. The `optest` benchmarks compare Torch and BoltOPs on matched inputs using `time_ms` event timing. Routing uses hidden size 4096, 8 active experts, and 128 or 2048 source tokens. GMM uses `K=4096`, `N=1280`, and 16 or 128 rows per expert.

Routing indices and counts use exact comparisons. FR BF16 uses `rtol=atol=1e-2`. The standalone FP8 path uses `rtol=atol=5e-2`. IR FP8 dequantized rows use `rtol=0.04`. GMM quantized codes allow a difference of 1 for BF16 and INT8 or 2 for FP8. The FP32 GMM scales use `rtol=1e-3, atol=1e-6` for BF16 and INT8, and `rtol=5e-2, atol=1e-5` for FP8.

## Source

Adapted from the [LightOp candidate at `62b4681`](https://github.com/HYGON-AI/lightop/tree/62b468136a2a1ef0a1543a82833a2e2a17e57e1f/python/lightop/moe). Migrated source and tests retain the original copyright and Apache-2.0 SPDX headers. The full license is in [`LICENSE-APACHE`](../../../LICENSE-APACHE).
