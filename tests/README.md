# Paper Experiment Runners

This directory contains the paper experiment runners. This runbook documents
their commands, inputs, and output locations.

## Model Set

Unless a task says otherwise, the reported five-model set is:

- `qwen3-8b`
- `qwen3-14b`
- `qwen3-32b`
- `llama-3.1-8b-instruct`
- `deepseek-r1-distill-qwen-14b`

`tests/model_identity.py` fixes the final campaign's model and tokenizer
snapshots. MSE, flip-rate and serving pass these revisions to the actual model
loaders and record them in worker configurations and results.

## Output Locations

Runners create artifacts in these locations:

- `output/`: heavy hidden states, generation artifacts, replay tensors, and
  portable run artifacts.
- `tests/<runner>/results/`: compact CSV/JSON summaries.
- `tests/<runner>/run_logs/`: run logs.
- `figures/<gpu_slug>/...`: generated plots from figure builders.
- `tables/...`: generated CSV/JSON/LaTeX table exports from table builders.

Plot and table builders generate `figures/` and `tables/` from completed run
artifacts for reporting.

## Final HEAL Configuration

`tests/configs/heal_final.json` selects the five-model grouped INT16 calibration
and full dual-FP16 GEMM compensation. The MSE, flip-rate, and serving runners
share it through `--heal-config-json`. Its calibration files are checked-in
inputs under `tests/configs/calibration/`.

The default `heal_full` cases mean final **HEAL**, protecting every layer.
`heal_plus_plus` means **HEAL-Base+Attn+Skip**, using the independent fixed
prefixes in `tests/configs/heal_attn_skip.json`. Only extra QKV protection is
skipped; Transformer layers still execute.

## Common Workflow

Long runs should normally use the shell wrappers under `tests/ops/`. The
expanded Python commands in each test directory are useful for dry runs,
debugging, or targeted reruns.

The precision implementation is selected by applying one vLLM patch before a
run:

```bash
scripts/vllm_incremental_build.sh prepare-version VLLM_HEAL
scripts/vllm_incremental_build.sh build

# run a test

scripts/vllm_incremental_build.sh revert-version
```

Native FP16/BF16, LayerCast, HEAL, and replay paths use Triton Attention.

## Runners

### Final-Hidden MSE

Runner: `tests/final-hidden-mse/run.py`

This runner generates FP32 LayerCast reference answers and final hidden states,
then replays the exact prompt plus generated-token sequence under other
precision modes. Generated reference artifacts usually live under:

```text
output/final-hidden-mse/<run_id>/generation_artifacts/
```

### Flip-Rate Analysis

Runner: `tests/flip-rate-analysis/run.py`

This runner generates answers under selected precision modes and compares them
against reference answers. It shares reference-generation artifacts with the
final-hidden runner when `--reference-generation-dir` is passed.

### MCR-Bench

Runner: `tests/mcr-bench/run.py`

Dataset:

- `MCR-Bench/combined_mcr_bench.jsonl` for `--domains all`
- `MCR-Bench/med_data/combined_med_data.jsonl`
- `MCR-Bench/legal_data/combined_legal_data.jsonl`
- `MCR-Bench/financial_data/combined_financial_data.jsonl`

Dry run:

```bash
python3.12 tests/mcr-bench/run.py --model qwen3-8b --dry-run
```

Standard ops wrapper:

```bash
bash tests/ops/05_mcr_bench.sh
```

The default paper workflow uses the fixed 4,500-question answer reference and
replays a separate original 100-question MSE panel. Rebuild its generation hidden
on H100 first, following `tests/mcr-bench/README.md`, then pass the same reference
directory on all three GPUs. The paper collector uses 100 MSE and 4,500 answer
records.

Table export is optional. When requested,
`tests/mcr-bench/build_mse_flip_table.py` writes generated CSV/JSON/LaTeX files
under `tables/`.

### ShareGPT Serving

Runner: `tests/sharegpt-benchmark/run.py`

This wraps the official vLLM serving benchmark path. Raw artifacts go under
`output/sharegpt-benchmark/<run_id>/`; new-run CSV/JSON summaries go under
`tests/sharegpt-benchmark/results/<run_id>/`.

### Error Contribution

Runner: `tests/error-contribution/run.py`

This replays sampled MedQA generated-token positions from final-hidden
generation artifacts and attributes residual/KV contribution to final-hidden
MSE. The Attention-skip ablation can be tuned with
`tests/error-contribution/tune_heal_variants.py` and exported as small JSON
policy files.

### Model Quality and Long Context

Runner: `tests/quality-benchmarks/run.py`. It shares the final HEAL calibration
with the primary runners and exposes the paper's quality protocols. The
directory README lists task parameters and evaluation dependencies.
`mmmlu.py --summary-only --output-dir <results>` merges all fourteen language
files into one aggregate from saved results.

### AWQ/GPTQ Compatibility

Runner: `tests/quantized/run.py`. `checkpoints.json` fixes the ten quantized
checkpoint revisions. Its explicit stages prepare dense weights,
generate FP32/native/HEAL answers, replay MedQA-200 hidden states, and score
the full 1,273-question test set. See the directory README for stage commands.

### QKV Distribution

Runner: `tests/qkv-distribution/run.py`

This runs BF16 eager MedQA generation with CUDA graph disabled and records
dynamic-range statistics for Q, K, and V tensors. Plot builders may write under
`figures/<gpu_slug>/qkv-distribution/`.

## Ops Scripts

`tests/ops/` contains reproducible command wrappers for longer experiment
flows. These scripts create generated artifacts under `output/`, `figures/`,
and `tables/` as needed.
