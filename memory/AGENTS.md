# Maintainer Notes

Keep this file limited to the final paper's experiment contract. Setup is in
`memory/ENVS.md`, patch behavior in `patches/README.md`, and experiment commands
in `tests/README.md`. Update these notes when the experiment workflow changes.

## Repository Inputs and Outputs

- Source and reproducible inputs live in `vllm/`, `patches/`, `scripts/`,
  `MCR-Bench/`, `tests/`, and `memory/`. Use these tracked paths as experiment
  inputs.
- `vllm/` is a submodule and may contain user edits. Do not reset or clean it
  without an explicit user request.
- `tests/configs/` contains final configurations and calibration inputs.
- `output/`, `figures/`, `tables/`, and runner-owned `results/`, `run_logs/`,
  hidden dumps, and caches are generated outputs, recreated by the runners and
  reporting scripts.
- MCR-Bench has 4,500 answer questions, 1,500 per domain, in
  `combined_mcr_bench.jsonl` and one `combined_*_data.jsonl` per domain. The paper
  MSE experiment uses the independent original 100-question generation-token
  panel in `tests/mcr-bench/data/`, selected separately from the answer panel.

## Paper Configurations

The five models are Qwen3-8B, Qwen3-14B, Qwen3-32B,
Llama-3.1-8B-Instruct, and DeepSeek-R1-Distill-Qwen-14B.

- Original BF16/FP16 are native-precision baselines. LayerCast FP32/TF32 uses
  compact resident weights and 32-bit execution. Significand Bits scans k=3–23
  on full-FP32 LayerCast; it has no serving-performance rows.
- HEAL-Base, HEAL-Base+Attn, HEAL-Base+Attn+Skip, and final HEAL are paper
  configurations of the unified `VLLM_HEAL` patch. Runtime modes are
  `HEAL_MODE=base|plus|full`; the Attention-skip ablation uses `plus` and the
  policy in `tests/configs/heal_attn_skip.json`.
- Final HEAL uses `tests/heal_config.py`, `tests/configs/heal_final.json`, and
  `tests/configs/calibration/` across MSE, flip-rate, quality, quantized, and
  serving experiments. It enables grouped INT16 KV and FP16 GEMM compensation,
  with all QKV/GEMM skip lists empty.
- The `numerical` execution profile uses BLASLt and exact FP16
  splitting. ShareGPT selects the fused `serving` profile. Both protect all
  layers and use the same algorithm and calibration.
- The Attention-skip ablation's fixed prefixes are 11/14/13/5/15 layers for
  Qwen3-8B/14B/32B, Llama-8B, and DeepSeek-14B. They skip extra INT16 QKV
  protection, while every Transformer layer still executes. The selection uses
  a validation8 median-MSE budget of 1.2x relative to HEAL-Base+Attn.

## Patch and Precision Contract

- Every patch is a standalone diff from the pinned vLLM submodule commit.
  Apply one patch to the clean base with
  `scripts/vllm_incremental_build.sh prepare-version VERSION`, run the
  experiment, then use `revert-version`.
- The paper patches are `VLLM_ORIGINAL`, `VLLM_LAYERCAST`,
  `VLLM_SIGNIFICAND_BITS`, `VLLM_HEAL`, `VLLM_DUMP_TENSORS`,
  `VLLM_QKV_DISTRIBUTION`, `VLLM_ERROR_CONTRIBUTION`, and
  `VLLM_ERROR_CONTRIBUTION_HEAL`.
- `VLLM_ORIGINAL` follows the requested vLLM dtype. Full FP32 requires strict
  Triton attention dot precision as well as torch matmul precision `highest`.
  All reported precision modes use `attention_backend=TRITON_ATTN`.
- LayerCast and Significand use `dtype=float32`; TF32 selects execution
  precision. Significand forces full-FP32 torch/Triton execution.
  HEAL uses FP16 resident weights and GEMM/attention inputs with an FP32 main
  residual stream and selected outputs.
- LayerCast resident weights default to BF16. Quantized FP32 references use
  `VLLM_LAYERCAST_STORAGE_DTYPE=float16`; quantized HEAL uses
  `HEAL_NORM_WEIGHT_KEEP_FP16=1` to preserve the same dequantized weights.
  `tests/quantized/checkpoints.json` fixes ten source checkpoints and their
  revisions; tokenizer revisions come from `tests/model_identity.py`.
- LayerCast, Significand, HEAL, and LayerCast tensor-dump runs compute and keep
  rotary cos/sin caches in FP32. HEAL's query casts are temporary.
- Original, LayerCast, Significand, and HEAL expose only optional
  `forward.norm.hidden` tracing. Dedicated analyzer patches capture detailed
  traces for tensor and error-attribution experiments. Performance runs use
  the corresponding standard patch with capture disabled.

## Numerical and Analyzer Experiments

- `tests/final-hidden-mse/run.py` uses the fixed MedQA-200 panel. It generates
  reference tokens with LayerCast FP32, saves generation-time
  `forward.norm.hidden` rows, then prefill-replays the exact prompt and generated
  token IDs. The MCR wrapper uses the same worker with its fixed paper panel.
- Generation and replay have 4096-token budgets. Default generation batch size
  is 200, capped at 16 for Qwen3-32B. Generation/replay GPU memory utilization
  defaults are 0.93/0.86. Qwen3-32B Significand replay uses 0.91; its final HEAL
  replay uses batch size 1 and token budget 4344.
- Generation artifacts live under
  `output/final-hidden-mse/<run_id>/generation_artifacts/<model_slug>/`.
  `--stage replay --generation-dir ...` reuses them. Token IDs, row metadata,
  generated hidden states, and replay metrics must refer to the same samples.
  Repeated suffix trimming keeps two periods and records removed-token counts.
- The final-hidden stage is after the final decoder layer/norm and before
  logits processing. Use recorded request IDs, token positions, token IDs, and
  padding metadata when splitting generation traces. Enable tracing only after
  engine initialization, clear warmup buffers, disable CUDA graphs/V1
  multiprocessing, and use chunked safetensors instead of concatenating dumps.
- `tests/qkv-distribution/run.py` uses BF16 eager MedQA generation and records
  `max(abs(x)) / std(abs(x), correction=0)` on attention inputs: Q/K after
  Q/K norm and RoPE where present, plus projection-split V.
- `tests/error-contribution/run.py` replays the 32-question MedQA calibration
  panel with full attribution and up to 1024 generated tokens per document.
  LayerCast FP32 saves residual/K/V/final-norm-input/final-hidden reference rows. BF16/FP16
  candidates save per-row MSE payloads. Residual-boundary MSE gives recursive
  contributions; WLS estimates the K/V direct fraction. HEAL attribution uses
  `VLLM_ERROR_CONTRIBUTION_HEAL` with the same trace stages.
- `VLLM_DUMP_TENSORS` provides the canonical boundary names shared with
  Significand rounding and selective QKV dumps.

## Reporting

- ShareGPT TPOT comes from `tests/sharegpt-benchmark/run_sharegpt_serving.py`
  and official `vllm bench serve` semantics. The paper uses 1024 prompts,
  max model length/batched tokens 8192, max sequences 256, request rate `inf`,
  and three serving runs per GPU across the seven paper configurations.
- Report memory as vLLM model-loading memory plus graph-capture memory when
  present, labeled `Mem. (GiB)`. Final HEAL TPOT error bars are SEM.
- MCR answer scoring normalizes registered terminal EOS on both sides while
  retaining original lengths and finish reasons. F/F remains agreement.
  `tests/mcr-bench/score.py` rescores saved generations directly.
- `tests/quality-benchmarks/` compares BF16 and final HEAL.
- Keep detailed metrics in result artifacts and use the runner model slugs for
  output directories. Keep task planning in the conversation.
