#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"

: "${SHAREGPT_REPEATS:=3}"
for repeat in $(seq 1 "$SHAREGPT_REPEATS"); do
run_cmd python3.12 tests/sharegpt-benchmark/run.py \
  $MODEL_SELECTOR \
  --run-id "${SHAREGPT_RUN}_r${repeat}" \
  --cases \
    original_bf16 layercast_tf32 layercast_fp32 \
    heal_base heal_plus heal_plus_plus heal_full \
  --heal-config-json "$HEAL_CONFIG" \
  --heal-policy-json "$HEAL_POLICY" \
  --resume \
  --keep-going
done
