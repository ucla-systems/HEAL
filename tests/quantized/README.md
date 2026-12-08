# W4A16 + HEAL on MedQA

Run one of the ten checkpoints in `checkpoints.json`. The runner uses the
campaign's 1,273 MedQA questions, places the fixed MedQA-200 subset first,
uses greedy decoding with 4,096 generated tokens, and reuses
`tests/final-hidden-mse` for generation, replay and MSE.

Download the recorded repository revision before running. For example:

```bash
python3 - <<'PY'
import json
from pathlib import Path
from huggingface_hub import snapshot_download

checkpoint = json.loads(Path("tests/quantized/checkpoints.json").read_text())["Qwen-Qwen3-14B__awq"]
snapshot_download(repo_id=checkpoint["quantized_model"], revision=checkpoint["revision"],
                  local_dir="/models/Qwen3-14B-AWQ")
PY
```

`prepare` converts the local snapshot into its effective FP16 weights by
applying the loaded Marlin quantization kernel to FP16 identity rows, splits
fused projections back to Hugging Face tensor names, and builds fixed prompt
IDs with the base-model tokenizer. The conversion uses the loaded
`quant_method.apply` for AWQ, native GPTQ and compressed-tensors, including
their zero points and activation ordering. The checkpoints labeled `__gptq`
contain four compressed-tensors models and one native Llama GPTQ model;
the Qwen3-8B compressed checkpoint uses asymmetric weights.

The default base tokenizer uses its separate recorded revision from
`tests/model_identity.py`. `--tokenizer` selects a corresponding local
tokenizer or another model ID; `--tokenizer-revision` selects its revision.
Prepare saves this selection for prompt construction, generation, replay
and answer decoding in later phases.

```bash
python3 tests/quantized/run.py --combo Qwen-Qwen3-14B__awq --stage prepare \
  --quant-model /models/Qwen3-14B-AWQ --dense-model /models/Qwen3-14B-AWQ-dense \
  --output output/quantized-medqa --dry-run
```

Remove `--dry-run` to perform the phase. Repeat with the same paths and the
next stage. Prepare and build the appropriate canonical patch between
execution phases using `scripts/vllm_incremental_build.sh` and revert afterward:

| Stage | Prepared implementation | Work |
|---|---|---|
| `prepare` | Compatible installed vLLM | Densify and tokenize |
| `reference` | `VLLM_LAYERCAST` | Own-checkpoint FP32 answers; save MedQA-200 hidden reference |
| `native` | `VLLM_ORIGINAL` | Native W4A16 answers |
| `heal` | Final `VLLM_HEAL` | HEAL on the same effective FP16 weights |
| `mse-native` | `VLLM_ORIGINAL` | Forced MedQA-200 replay with native W4A16 |
| `mse-heal` | Final `VLLM_HEAL` | Forced MedQA-200 replay with HEAL |
| `score` | Completed results | Flip rate, accuracy and MSE |

Reference and HEAL operate on the dense checkpoint; native W4A16 uses the
quantized snapshot. Reference sets `VLLM_LAYERCAST_STORAGE_DTYPE=float16`;
HEAL sets `HEAL_NORM_WEIGHT_KEEP_FP16=1` in its output-local preset. These
preserve the quantized checkpoint's effective FP16 weights and norm weights.
The shared numerical profile disables paired GEMM and presplit norm and
uses exact splitting. Serving performance uses its separate profile.

Flip rate compares each mode with the same checkpoint's FP32 answers;
accuracy uses MedQA gold labels. The campaign parser treats a parse failure
or length-limited response as F, and F/F as agreement. MSE uses the first
200 reference generations and their hidden states. The runner fixes generation
chunk sizes per checkpoint and caps the engine at 64 sequences. Run phases sequentially.

The MedQA inputs in `data/` are the original
[MedQA](https://github.com/jind11/MedQA) test data and fixed stratified subset.
Generated prompts, weights, tensors and answers go under the supplied paths.
Use the prepared vLLM Python environment with Torch, Safetensors and
Transformers.
