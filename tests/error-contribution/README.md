# error-contribution

MedQA residual/KV error-contribution replay and HEAL-Base+Attn+Skip policy
selection. The paper uses the fixed 32-question calibration panel and an
independent eight-question validation panel in `subsets/`, with FP32 LayerCast
generation artifacts from `tests/final-hidden-mse`.

Calibration uses `--full-replay-attribution --max-replay-tokens-per-doc 1024`
so prefix-KV means use complete per-document token prefixes.

The FP32 LayerCast reference stores selected rows for:

- `layer_<i>.input_layernorm.output.residual`
- `layer_<i>.post_attention_layernorm.output.residual`
- `attention.k_full.<i>` and `attention.v_full.<i>`
- `forward.norm.input`
- `forward.norm.hidden`

BF16/FP16/HEAL-family candidate replays use Triton attention, read the matching FP32 reference batch, and write compact per-stage per-row MSE payloads. They also keep only the selected raw candidate tensors needed for the current attribution split (`attention.q`, full-prefix K/V, `attention.core_output`, MLP input/output, and the FP32 MLP oracle). For current HEAL-family attribution, those payloads are aggregated into:

- `*_residual_kv_mse_points.csv`: one row per selected token/layer, with residual MSE, KV MSE, local update MSE, cross terms, and prefix-KV MSE.
- `*_residual_kv_wls_by_layer.csv`: per-layer WLS coefficients and diagnostic means.
- `*_recursive_truncation_contribution_ratios.{csv,png}`: stacked Attention/MLP/KV final-share bars with a right-axis layer-ending MSE line.
- `streaming-panels/*.png`: 16-layer scatter panels for MLP, attention input, attention prefix-KV, and KV input relations.

The current contribution model is fit per layer from per-token scalar rows:

- `kv_mse ~= input_residual_mse`
- `attention_delta_mse ~= input_residual_mse + prefix_kv_mse`
- `mlp_delta_mse ~= post_attention_residual_mse`

Here `attention_delta_mse` and `mlp_delta_mse` are `MSE(after - before)`. The reported cross term is `E[before * (after - before)]`, computed from `mean_product - before_mse`. `prefix_kv_mse` is a within-document prefix mean and includes the token's own KV row. The local fits use normalized Theil-Sen slopes with a non-negative weighted-median intercept. MSE jump outliers are excluded before fitting and plotting layer MSE.

Run calibration, validation and policy export:

```bash
export REF_GEN_DIR=output/final-hidden-mse/<reference_run>/generation_artifacts
export EC_RUN=calibration32
export TUNE_RUN=heal_attn_skip_validation8
bash tests/ops/02_error_contribution_policy.sh
```

Start from a clean `vllm/` checkout with incremental-build patches reverted. The script applies one selected patch, runs the requested modes, then reverts the patch. Default reference/BF16/FP16 modes use `VLLM_ERROR_CONTRIBUTION`; `heal_base` and `heal_plus` use the additional `VLLM_ERROR_CONTRIBUTION_HEAL` patch and should be run separately from the reference/BF16/FP16 modes.

If calibration CSVs already exist, use the same `REF_GEN_DIR`, `EC_RUN` and
`TUNE_RUN` values and run only validation/export:

```bash
bash tests/ops/02b_heal_policy_tuning.sh
```

`tune_heal_variants.py` searches initial layer prefixes `0..k-1` that skip QKV
protection. A candidate passes when its validation8 median final-hidden MSE is
at most 1.2x the HEAL-Base+Attn baseline. The paper prefixes are 11/14/13/5/15
layers for Qwen3-8B/14B/32B, Llama-8B and DeepSeek-14B, recorded in
`tests/configs/heal_attn_skip.json`.

Validation writes `validation_evaluations.csv`, `selection_orders.csv`,
`heal_variant_tuning.json`, `heal_variant_env.json`, and a run-level summary.
Exported policy JSONs under `tests/error-contribution/policies/` are generated
artifacts. Pass one with `--heal-policy-json` to reproduce the selected
`heal_plus_plus_*` ablation. Final `heal_full_*` uses the independent all-layer
configuration in `tests/configs/heal_final.json`.
