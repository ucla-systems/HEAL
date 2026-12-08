# BF16 and final HEAL model quality

Install the quality dependencies in the vLLM Python environment, then prepare
and run each implementation separately:

```bash
python3 -m pip install -r tests/quality-benchmarks/requirements.txt

scripts/vllm_incremental_build.sh prepare-version VLLM_ORIGINAL
python3 tests/quality-benchmarks/run.py --model Qwen/Qwen3-14B \
  --variant original_bf16 --output output/quality-bf16 --dry-run
python3 tests/quality-benchmarks/run.py --model Qwen/Qwen3-14B \
  --variant original_bf16 --output output/quality-bf16
scripts/vllm_incremental_build.sh revert-version

scripts/vllm_incremental_build.sh prepare-version VLLM_HEAL
python3 tests/quality-benchmarks/run.py --model Qwen/Qwen3-14B \
  --variant heal_final --output output/quality-final --dry-run
python3 tests/quality-benchmarks/run.py --model Qwen/Qwen3-14B \
  --variant heal_final --output output/quality-final
scripts/vllm_incremental_build.sh revert-version
```

`--variant heal_final` is the default. `original_bf16` runs every task with
`dtype=bfloat16` and `VLLM_ORIGINAL`, clearing inherited HEAL settings;
`heal_final` uses `dtype=float16` and `VLLM_HEAL`. The two variants share model,
tokenizer and dataset revisions, prompts and sampling settings. Their task
outputs go under `output/quality-bf16/` and `output/quality-final/`, respectively.

`--tasks` selects individual benchmarks. For a local snapshot, use
`--model /path/to/snapshot --model-id Qwen/Qwen3-14B`.
The model and tokenizer use revision
`40c069824f4251a91eefaf281ebe4c544efd3e18`.

| Task | Paper protocol |
|---|---|
| `wikitext2` | Official rolling likelihood, 4K windows, thinking off |
| `mmlu-redux` | Generative zero-shot, thinking on |
| `ifeval` | Prompt-level strict accuracy, thinking on |
| `math500` | LightEval `lighteval\|math_500\|0\|0` |
| `livecodebench` | LightEval `extended\|lcb:codegeneration_v5\|0\|0`, 167 problems |
| `ruler` | Four tasks × six lengths × two instances, thinking off |
| `mmmlu` | Fourteen languages, the same 1,404 fixed indices per language |

Thinking tasks use temperature 0.6, top-p 0.95, top-k 20, seed 1234, 32,768
generated tokens and a 40,960-token context. RULER uses
4K/8K/16K/32K/64K/128K contexts with the paper's YaRN override;
`ruler.py` retains two samples per task/length and VT's one in-context example.
It also fixes the synthetic tasks' tokenizer to the model revision.

The HEAL variant uses `tests/configs/heal_final.json`.
Quality uses its numerical profile with paired GEMM and presplit norm disabled,
exact splitting enabled, and `HEAL_FUSED_STACKED_MAX_M=0`.
Both variants run MATH-500 and LiveCodeBench through the small `lighteval_heal.py` wrapper,
which supplies eager execution and Triton attention to LightEval's vLLM model.
Requirements pin Harness 0.4.9.2, LightEval 0.10.0 and Transformers 4.57.6;
install the repository's vLLM build separately.

MMMLU fixes both `cais/mmlu` and OpenAI MMMLU revisions and uses
`mmmlu_indices.json`. `--dataset-json` accepts saved preselected rows;
`--languages en,ar,...` selects languages. To rescore saved responses:

```bash
python3 tests/quality-benchmarks/mmmlu.py --summary-only \
  --variant original_bf16 --output-dir output/quality-bf16/mmmlu14
python3 tests/quality-benchmarks/mmmlu.py --summary-only \
  --variant heal_final \
  --output-dir output/quality-final/mmmlu14
```

The parser takes the first standalone A/B/C/D after the last `</think>`.
`Answer: D` yields D. Summary generation reparses the saved JSONL responses.
Run commands and configuration are saved in `run.json`.
