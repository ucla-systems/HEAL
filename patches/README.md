# vLLM Paper Patches

Each patch is a standalone diff against the pinned `vllm/` submodule commit.
Apply one patch at a time; the unpatched checkout is the common base.

| Patch | Paper use |
|---|---|
| `VLLM_ORIGINAL.patch` | Original BF16/FP16 baselines and optional final-hidden capture |
| `VLLM_LAYERCAST.patch` | FP32/TF32 LayerCast baselines and FP32 numerical references |
| `VLLM_SIGNIFICAND_BITS.patch` | 3–23 bit significand precision experiments |
| `VLLM_HEAL.patch` | HEAL-Base, Base+Attn, Base+Attn+Skip, and final HEAL configurations |
| `VLLM_QKV_DISTRIBUTION.patch` | Q/K/V dynamic-range statistics |
| `VLLM_ERROR_CONTRIBUTION.patch` | Residual/KV error attribution |
| `VLLM_ERROR_CONTRIBUTION_HEAL.patch` | HEAL residual/KV error attribution |
| `VLLM_DUMP_TENSORS.patch` | Tensor-boundary and channel-outlier experiments |

The final configurations and calibration inputs live in `tests/configs/`;
commands and fixed dataset panels are documented in `tests/README.md`.

## Precision and Final-Hidden Capture

Original follows the requested vLLM dtype. The patch also controls Triton
unified-attention QK/PV dot precision: `VLLM_FLOAT32_MATMUL_PRECISION=highest`
selects `input_precision="ieee"` for strict FP32. Set torch matmul precision
and Triton dot precision for the respective operators. Paper runners use
Triton attention.

LayerCast and Significand use `dtype=float32`. LayerCast selects FP32 or TF32
through precision settings while retaining compact weights. Its default
resident weight dtype is BF16; W4A16 references use
`VLLM_LAYERCAST_STORAGE_DTYPE=float16` to preserve FP16-dequantized weights.
The supported storage selections are `float16` and `bfloat16`.

HEAL uses FP16 resident weights and GEMM/attention inputs with an FP32 residual
stream and selected operator outputs. Its RMSNorm CUDA kernels take FP32
activations/residuals and cast compact norm weights to FP32 inside the kernel.
LayerCast, Significand, HEAL, and LayerCast-FP32 tensor dumps compute and retain
rotary cos/sin caches in FP32.

Original, LayerCast, Significand, and HEAL can capture
`forward.norm.hidden`, the output after the final decoder layer/norm and
before logits processing. Capture is disabled for serving-performance runs.
Generation traces include request, token-position, token-ID, and padding
metadata for replay alignment. Detailed tensors use the analyzer patches.

## HEAL Configurations

The unified patch uses `HEAL_MODE=base|plus|full`:

| Paper configuration | Runtime selection |
|---|---|
| HEAL-Base | `base`: FP32 stream/output, FP16 GEMM and native FP16 attention |
| HEAL-Base+Attn | `plus`: INT16 Q/K/V protection with dual-FP16 attention |
| HEAL-Base+Attn+Skip | `plus` with `tests/configs/heal_attn_skip.json` |
| Final HEAL | `full` with `tests/configs/heal_final.json` and calibration inputs |

The Attention-skip ablation skips extra Q/K/V protection in selected early
layers; every Transformer layer still executes. Final HEAL uses grouped INT16
KV and dual-FP16 GEMM compensation on every layer.
The FP16 GEMM compensation decomposes `x` as `x1 * 32 + x2 / 32` and
combines the two FP16 products in FP32. The `numerical` profile uses BLASLt;
the `serving` profile uses fused operators with the same
algorithm and calibration. Both protect all layers.

## Significand Precision Scan

`VLLM_SIGNIFICAND_BITS` selects k=3–23 and forces the full-FP32 LayerCast
path, torch matmul precision `highest`, TF32 disabled, and Triton dot
precision `ieee`. Rounding occurs at model tensor boundaries rather than
inside each primitive operation.

`VLLM_SIGNIFICAND_BOUNDARY_SET=all` rounds the canonical linear, embedding,
RMSNorm, activation, split Q/K/V, Q/K norm, rotary Q/K, attention-output, and
logits boundaries. RMSNorm tuple outputs include the updated hidden and
residual tensors.

Boundary names match `VLLM_DUMP_TENSORS`. The raw lm_head linear output is
`lm_head.linear.logits`; `forward.logits` is after logits processing and
before sampling. Significand applies rounding to both tensors; logit capture
uses `VLLM_DUMP_TENSORS`.

## QKV and Error-Contribution Analyzers

`VLLM_QKV_DISTRIBUTION` records
`max(abs(x)) / std(abs(x), correction=0)` for the Q, K, and V passed into
`self.attn(q, k, v)`: Q/K after Q/K norm and RoPE where present, plus the
matching projection-split V. `VLLM_QKV_DISTRIBUTION_FILE` selects the
statistics output; `tests/qkv-distribution/run.py` runs BF16 eager generation.

`VLLM_ERROR_CONTRIBUTION` traces sampled MedQA replay rows. LayerCast FP32
saves residual anchors, K/V, final-norm input, and final hidden. BF16/FP16
candidates compare those reference tensors and save compact per-row MSE.
Residual-boundary MSE gives recursive contributions; WLS estimates the K/V
direct fraction. `VLLM_ERROR_CONTRIBUTION_HEAL` provides the corresponding
HEAL attention attribution. Both use `tests/error-contribution/`.

## Tensor Dumps

`VLLM_DUMP_TENSORS` follows the requested BF16/FP16/TF32/strict-FP32
baseline path, or selects LayerCast FP32 with
`VLLM_LAYERCAST_FORCE_FP32=1`.
Run with CUDA graphs disabled and enable tracing after engine initialization
so warmup/profile passes are excluded.

Select one `VLLM_DUMP_TENSORS_MODE` per run:

- `everything` captures canonical model boundaries. Layer names use
  `layer_{i}.{op_name}.{tensor_name}`, including split
  `self_attn.qkv_proj.output.q/k/v`, Q/K norm, rotary Q/K,
  `self_attn.attention.output`, residual boundaries, and MLP outputs.
  Top-level stages include `forward.embed_tokens.output`,
  `forward.norm.hidden`, `lm_head.linear.logits`, and `forward.logits`.
- `qkv` captures attention-input Q/K from
  `layer_*.self_attn.rotary_emb.output.q/k` and V from
  `layer_*.self_attn.qkv_proj.output.v`.
Captures use chunked safetensors.

## Apply and Build

```bash
scripts/vllm_incremental_build.sh prepare-version VLLM_ORIGINAL
# Run the experiment.
scripts/vllm_incremental_build.sh revert-version
```

`prepare-version` applies the selected patch to the clean base and builds it.
See `scripts/README.md` for build settings.
