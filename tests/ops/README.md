# Experiment Operation Scripts

These entrypoints run the paper experiments. Set `RUN_STAMP` once so generation,
replay, and figure tasks share run IDs:

```bash
export RUN_STAMP=$(date -u +%Y%m%dT%H%M%SZ)
export GPU_SLUG=NVIDIA_H100_80GB_HBM3
export GPU_LABEL=H100
```

Main MedQA generation/replay uses the fixed 200-question panel at
`tests/quantized/data/medqa_test_stratified_random200_seed20260503.jsonl`
with `MEDQA_LIMIT=200`. Calibration and policy tuning retain their separate
32-question calibration and 8-question validation inputs.

MedQA flip generation uses `MEDQA_GENERATION_BATCH_SIZE=32`; the 32B runner
caps itself at 16. The non-significand cases and `k03..k23` sweep have separate
entrypoints. Override `MODEL_SELECTOR` for a subset of models:

```bash
export MODEL_SELECTOR="--model qwen3-8b"
```

Scripts:

- `01_medqa_reference.sh`: FP32 LayerCast MedQA generation artifacts.
- `02_error_contribution_policy.sh`: calibration32 attribution, validation8
  HEAL-Base+Attn+Skip selection with a 1.2x median-MSE budget, and policy export.
- `02b_heal_policy_tuning.sh`: validation8 selection and policy export from
  completed calibration attribution CSVs.
- `03_medqa_mse.sh`: MedQA final-hidden MSE replay.
- `03c_medqa_flip_other_generation.sh`: MedQA flip-rate generation for non-significand cases: LayerCast, native FP16/BF16, and HEAL-family modes.
- `03d_medqa_flip_significand_generation.sh`: MedQA flip-rate generation for the `significand_k03..k23` sweep only.
- `04_sharegpt_tables.sh`: seven ShareGPT serving configurations, each repeated
  three times, with CSV/JSON summaries.
- `05_mcr_bench.sh`: fixed MCR answer reference, independent 100-question replay
  MSE, and 4,500-question answer-flip generation with table export. Prepare the
  shared H100 generation hidden using [`../mcr-bench/README.md`](../mcr-bench/README.md).
- `06_arith_vs_trunc.sh`: five-model, eight-question operator truncation analysis
  on the first eight calibration32 rows, with CSV summaries and PNG/PDF figures;
  see [`../arith-vs-trunc/README.md`](../arith-vs-trunc/README.md).

`HEAL_CONFIG` defaults to `tests/configs/heal_final.json`; `HEAL_POLICY` defaults
to `tests/configs/heal_attn_skip.json`. Tuning writes `TUNED_HEAL_POLICY`;
set `HEAL_POLICY` to that path to use a regenerated ablation policy.

Common inputs are defined in `common.sh`. Set `OPS_DRY_RUN=1` to print the
experiment commands.

The MCR defaults are `MCR_LIMIT=4500` for flips and `MCR_MSE_LIMIT=100` for
hidden replay. The default paper protocol uses frozen answer anchors and the
separate original MSE token panel, with the same rebuilt H100 generation hidden
copied to every GPU. `MCR_GENERATION_DIR` defaults to
`output/mcr-paper-reference-hidden`. For a smoke run, set both limits to a small
value.
