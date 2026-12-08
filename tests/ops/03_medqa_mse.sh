#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"

run_cmd python3.12 tests/final-hidden-mse/run.py \
  $MODEL_SELECTOR \
  --stage replay \
  --run-id "$MEDQA_MSE_RUN" \
  --generation-dir "$REF_GEN_DIR" \
  --limit "$MEDQA_LIMIT" \
  --replay-generated-token-limit "$MEDQA_MAX_NEW_TOKENS" \
  --prefill-modes \
    layercast_fp32_prefill_ref layercast_fp32_prefill layercast_tf32_prefill \
    original_fp16_prefill original_bf16_prefill \
    $MANTISSA_PREFILL_MODES \
    heal_base_prefill heal_plus_prefill heal_plus_plus_prefill heal_full_prefill \
  --heal-config-json "$HEAL_CONFIG" \
  --heal-policy-json "$HEAL_POLICY" \
  --resume
