# HEAL

Code and MCR-Bench data for [Demystifying Numerical Instability in LLM Inference:
Achieving Reproducible Inference for Mission-Critical Tasks with HEAL](https://arxiv.org/abs/2606.21023).
The repository contains vLLM patches, calibration inputs, and evaluation runners.
Model weights and generated artifacts are produced locally.

## Paper Configurations

| Configuration | Behavior |
|---|---|
| Original (BF16/FP16) | Native vLLM precision baselines |
| LayerCast (FP32/TF32) | Compact resident weights with FP32 or TF32 execution |
| Significand Bits | LayerCast FP32 with a 3–23 bit significand sweep |
| HEAL-Base | FP32 residual stream and outputs, FP16 GEMM and Attention inputs |
| HEAL-Base+Attn | Adds INT16 Q/K/V protection and dual-FP16 Attention |
| HEAL-Base+Attn+Skip | Ablation: selected early layers use the Base Attention path |
| HEAL | Grouped INT16 KV codec and dual-FP16 GEMM compensation on all layers |

Every Transformer layer executes in the Attention-skip ablation. Final HEAL
uses full compensation on all layers.
Five-model final settings and calibration files live in
`tests/configs/heal_final.json` and `tests/configs/calibration/`. MSE, flip-rate,
and serving runners share these settings. The independent Attention-skip
ablation uses `tests/configs/heal_attn_skip.json`.
Numerical, quality, and quantized runs use exact FP16 splitting through BLASLt;
ShareGPT uses the fused serving profile. Both retain full layer protection.

## Reproduce Paper Results

Use these experiment entrypoints after setup. Each directory's README gives
the fixed inputs, configuration and output paths.

| Paper results | Entrypoint |
|---|---|
| MCR flip rates and final-hidden MSE | [MCR-Bench](tests/mcr-bench/README.md): fixed 4,500-question answers and original 100-question MSE panel, on three GPUs |
| TPOT and memory | [ShareGPT](tests/sharegpt-benchmark/README.md): seven configurations, three serving runs per GPU |
| Model quality and long context | [Quality](tests/quality-benchmarks/README.md): native BF16 and final HEAL |
| W4A16 compatibility | [Quantized models](tests/quantized/README.md): ten fixed checkpoints |
| MedQA MSE, flip rates, and QKV analysis | [Experiment runbook](tests/README.md): fixed MedQA-200 and separate calibration panels |

## Repository Layout

- `MCR-Bench/`: local MCR-Bench JSONL data. The root file contains all
  questions, and each domain subdirectory keeps one combined JSONL file.
- `tests/`: active experiment runners for final-hidden MSE, flip-rate analysis,
  MCR-Bench, ShareGPT serving, QKV distribution, and error contribution.
- `patches/`: standalone vLLM implementation diffs. Each patch is applied to a
  clean `vllm/` checkout before a run.
- `scripts/`: setup, patch, and incremental-build helpers.
- `vllm/`: the editable vLLM checkout or submodule used by the experiments.
- `memory/AGENTS.md`: short maintainer notes.
- `memory/ENVS.md`: NVIDIA/AMD environment setup instructions.

## Generated Artifacts

The following directories are output locations. They can be absent from a fresh
checkout and recreated by the runners or plotting/table scripts:

- `output/`: heavy generation artifacts, hidden-state dumps, tensors, and
  replay outputs.
- `tests/*/results/` and `tests/*/run_logs/`: compact summaries and logs owned
  by each runner.
- `figures/`: generated plots.
- `tables/`: generated CSV/JSON/LaTeX table exports.

Plot and table builders generate `figures/` and `tables/` from completed run
artifacts for reporting.

## Setup

First prepare the machine environment using `memory/ENVS.md`. Once Python,
CUDA or ROCm, and the basic build dependencies are ready, initialize the vLLM
checkout and run the build helper:

```bash
git submodule update --init --recursive
scripts/vllm_incremental_build.sh setup --confirm-setup-or-configure
scripts/vllm_incremental_build.sh configure --confirm-setup-or-configure
scripts/vllm_incremental_build.sh build
```

For build-helper details, see `scripts/README.md`.

## Patch Workflow

Experiment versions live under `patches/`. Apply one version to a clean vLLM
tree, build it, run the experiment, then revert:

```bash
scripts/vllm_incremental_build.sh prepare-version VLLM_HEAL

# run one or more experiments

scripts/vllm_incremental_build.sh revert-version
```

Useful commands:

```bash
scripts/vllm_incremental_build.sh list-versions
scripts/vllm_incremental_build.sh status
```

## MCR-Bench

The active MCR-Bench data files (4,500 questions, 1,500 per domain) are:

- `MCR-Bench/combined_mcr_bench.jsonl`
- `MCR-Bench/med_data/combined_med_data.jsonl`
- `MCR-Bench/legal_data/combined_legal_data.jsonl`
- `MCR-Bench/financial_data/combined_financial_data.jsonl`

The runner is `tests/mcr-bench/run.py`. The paper workflow uses the combined
`all` domain and the fixed reference protocol documented in
`tests/mcr-bench/README.md`.

## Experiment Entrypoints

The experiment commands are documented in `tests/README.md`:

- `tests/final-hidden-mse/run.py`: final-hidden reference generation and replay
  MSE.
- `tests/flip-rate-analysis/run.py`: answer flip-rate generation and parsing.
- `tests/mcr-bench/run.py`: MCR-Bench wrapper around the two runners above.
- `tests/sharegpt-benchmark/run.py`: ShareGPT serving benchmark wrapper.
- `tests/qkv-distribution/run.py`: BF16 eager Q/K/V dynamic-range experiment.
- `tests/error-contribution/run.py`: residual/KV attribution experiment.
- `tests/quality-benchmarks/run.py`: model-quality and long-context protocols.
- `tests/quantized/run.py`: fixed-checkpoint AWQ/GPTQ compatibility experiments.

Most long experiment commands are wrapped in `tests/ops/`.

## License

The code in this repository is released under the Apache License 2.0 (see
`LICENSE`). The MCR-Bench data in `MCR-Bench/` is derived from existing public
datasets; each subset remains subject to the license of its original source
dataset.
