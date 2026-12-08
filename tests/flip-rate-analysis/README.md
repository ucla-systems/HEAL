# flip-rate-analysis

Direct non-eager generation flip-rate runner for the MedQA prompt set captured by `tests/final-hidden-mse`.

The runner uses an existing full-FP32 LayerCast generation artifact as the prompt/reference source, then runs the same unique precision families as the final-hidden MSE test with ordinary `LLM.generate()`:

- LayerCast FP32 and TF32
- Original FP16 and BF16, both forced through `TRITON_ATTN`
- Significand k03-k23
- HEAL base, plus, plus-plus (QKV protection skipping), and full. Full HEAL
  uses the shared final grouped-KV and all-layer FP16 compensation preset.

Each mode generates up to 4096 tokens per sample, records the actual generated token IDs, decodes each MedQA answer as `A`, `B`, `C`, `D`, or `F`, and writes answer-flip metrics against the reference artifact answer. `F` means parsing failed or generation hit the max-token limit.

MCR-Bench reference artifacts use `--answer-parser mcr-bench`, which reads the `target_kind` metadata written by `tests/final-hidden-mse/run.py --dataset-kind mcr-bench`.


Run the full experiment:

```bash
python tests/flip-rate-analysis/run.py --all-models --reference-generation-dir output/final-hidden-mse/<reference_run>/generation_artifacts --run-id flip_rate_$(date -u +%Y%m%dT%H%M%SZ)
```

Outputs:

```text
output/flip-rate-analysis/<run_id>/<model_slug>/<mode>/generated_tokens.jsonl
output/flip-rate-analysis/<run_id>/<model_slug>/<mode>/answers.jsonl
tests/flip-rate-analysis/results/<run_id>/<model_slug>/metrics.csv
tests/flip-rate-analysis/results/<run_id>/<model_slug>/metrics.json
```

Start from a clean `vllm/` checkout with incremental-build patches reverted. The script uses `scripts/vllm_incremental_build.sh prepare-version` and `revert-version`, matching the final-hidden MSE workflow.


## Final HEAL configuration

`--heal-config-json tests/configs/heal_final.json` selects the final paper
configuration and its calibration files. Full HEAL uses grouped INT16 KV and
FP16 GEMM compensation on every layer. Resolved settings are recorded with the
run outputs.

`--heal-policy-json tests/configs/heal_attn_skip.json` is independent of the
final preset and applies only to the `heal_plus_plus` ablation.
