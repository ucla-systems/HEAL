# ShareGPT Serving Benchmark

This runner executes vLLM's official serving benchmark path for ShareGPT:
it applies one canonical vLLM patch at a time, starts `vllm serve`, runs
`vllm bench serve`, and collects the resulting metrics.

Default setup:

- models: Qwen3-8B, Qwen3-14B, Qwen3-32B, Llama-3.1-8B-Instruct,
  DeepSeek-R1-Distill-Qwen-14B
- dataset: `output/sharegpt_bench/data/sharegpt_vicuna_subset4096.json`
- prompts: 1024
- `--max-model-len 8192`
- `--max-num-batched-tokens 8192`
- `--max-num-seqs 256`
- request rate: `inf`
- cases: Original BF16, LayerCast FP32/TF32, HEAL-Base,
  HEAL-Base+Attn, HEAL-Base+Attn+Skip, and full HEAL (`heal_full`)
- all cases pass `--attention-backend TRITON_ATTN`
- full HEAL uses the calibrated grouped-KV preset with FP16 compensation
  on every layer

The default input is built automatically when missing. To prepare it separately
or reuse a downloaded full source:

```bash
python3 tests/sharegpt-benchmark/prepare_data.py
# or add --source /path/to/ShareGPT_V3_unfiltered_cleaned_split.json
```

`data/sharegpt_manifest.json` pins the upstream revision and SHA256. The paper
input is its first 4,096 conversations in the original order, serialized with
UTF-8 / indent 2 / no trailing newline. Rebuilding reproduces the archived
29,537,958-byte file exactly (SHA256
`6808f5b6515ba8135f29929a2ac2ddfef7c55ba1f63cabba67ebf5054f054346`).
The pinned vLLM sampler then shuffles with seed 0, applies the model tokenizer's
length filters, and selects 1,024 requests. Duplicate conversation IDs in the
source are retained. A custom `--dataset-json` runs on the supplied input;
the matrix manifest and serving results record its actual SHA256.

Model weights and both server/client tokenizers use `tests/model_identity.py`'s
fixed snapshots. The serving client receives a local tokenizer snapshot.

Run the paper's three repetitions on each GPU:

```bash
SHAREGPT_RUN=paper_a100 bash tests/ops/04_sharegpt_tables.sh
```

Use `paper_h100` and `paper_mi300x` on the other machines. The wrapper writes
`paper_a100_r1`, `_r2`, and `_r3` summaries. Report the mean of the three
`official_mean_tpot_ms` values, with SEM = sample standard deviation / √3.
A single execution is available through `run.py`.

Print the serving benchmark plan:

```bash
python tests/sharegpt-benchmark/run.py \
  --model qwen3-8b \
  --cases original_bf16 layercast_tf32 heal_base \
  --dry-run
```

Raw serving outputs go under `output/sharegpt-benchmark/<run_id>/...`.
Aggregated JSON/CSV results go under
`tests/sharegpt-benchmark/results/<run_id>/`. The summary includes
`memory_usage_gib`, defined as vLLM model-loading memory plus CUDA graph memory
(`model_loading_memory_gib + graph_capture_memory_gib`), matching the table
column `GPU Memory (GiB)`.


## Final HEAL configuration

`--heal-config-json tests/configs/heal_final.json` selects the final paper
configuration and its calibration files. Full HEAL uses grouped INT16 KV and
FP16 GEMM compensation on every layer. Resolved settings are recorded with the
run outputs.

`--heal-policy-json tests/configs/heal_attn_skip.json` is independent of the
final preset and applies only to the `heal_plus_plus` ablation.

The lower-level `run_sharegpt_serving.py` accepts the same `--heal-config-json`
option. `--heal-mode full` selects final HEAL.

The shared preset records the `serving` execution profile here: it keeps the
architecture defaults for pair GEMM and pre-split normalization. Numerical
MSE/flip/quality/quantized runs use the same algorithm and calibration files
with pair GEMM and pre-split normalization disabled and exact splitting enabled.
