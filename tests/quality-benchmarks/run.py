#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the paper's BF16 and final HEAL quality protocols."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TASKS = ("wikitext2", "ruler", "mmlu-redux", "ifeval", "math500", "livecodebench", "mmmlu")
sys.path.insert(0, str(ROOT / "tests"))
from heal_config import DEFAULT_CONFIG, clear_env, load_final_config


def commands(args: argparse.Namespace) -> list[list[str]]:
    dtype = "bfloat16" if args.variant == "original_bf16" else "float16"
    base = {"pretrained": args.model, "dtype": dtype, "trust_remote_code": True,
            "gpu_memory_utilization": 0.93, "seed": 1234, "enforce_eager": True,
            "attention_backend": "TRITON_ATTN"}
    if args.revision:
        base["revision"] = args.revision
        base["tokenizer_revision"] = args.revision
    sampling = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_gen_toks": 32768, "do_sample": True}

    def lm(task, extra, output, *, generate=False, ruler=False):
        cli = [sys.executable, str(HERE / "ruler.py")] if ruler else ["lm_eval"]
        cli += ["--model", "vllm", "--model_args", json.dumps({**base, **extra}),
                "--tasks", task, "--batch_size", "auto", "--output_path", str(args.output / output), "--seed", "1234"]
        if generate:
            cli += ["--gen_kwargs", json.dumps(sampling), "--log_samples", "--apply_chat_template"]
        if ruler:
            cli += ["--log_samples", "--apply_chat_template", "--metadata",
                    json.dumps({"max_seq_lengths": [4096, 8192, 16384, 32768, 65536, 131072]})]
        return cli

    thinking = {"max_model_len": 40960, "enable_thinking": True, "think_end_token": "</think>"}
    le_args = (f"model_name={args.model},dtype={dtype},gpu_memory_utilization=0.93,"
               "max_model_length=40960,seed=1234,trust_remote_code=true,"
               "generation_parameters={seed:1234,temperature:0.6,top_p:0.95,top_k:20}")
    if args.revision:
        le_args += f",revision={args.revision}"
    plan = {
        "wikitext2": lm("wikitext", {"max_model_len": 4097, "enable_thinking": False, "max_num_batched_tokens": 2048}, "wikitext2"),
        "ruler": lm("niah_single_2,ruler_vt,ruler_fwe,ruler_qa_hotpot", {
            "max_model_len": 131072, "enable_thinking": False, "max_num_seqs": 256,
            "max_num_batched_tokens": 16384, "hf_overrides": {"rope_parameters": {
                "rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768, "rope_theta": 1000000}}}, "ruler", ruler=True),
        "mmlu-redux": lm("mmlu_redux_generative", thinking, "mmlu-redux", generate=True),
        "ifeval": lm("ifeval", thinking, "ifeval", generate=True),
        "math500": [sys.executable, str(HERE / "lighteval_heal.py"), "vllm", le_args, "lighteval|math_500|0|0", "--use-chat-template", "--output-dir", str(args.output / "math500"), "--save-details"],
        "livecodebench": [sys.executable, str(HERE / "lighteval_heal.py"), "vllm", le_args, "extended|lcb:codegeneration_v5|0|0", "--use-chat-template", "--output-dir", str(args.output / "livecodebench"), "--save-details"],
    }
    command = [sys.executable, str(HERE / "mmmlu.py"), "--model", args.model,
               "--output-dir", str(args.output / "mmmlu14"), "--variant", args.variant,
               "--dtype", dtype]
    if args.dataset_json:
        command += ["--dataset-json", str(args.dataset_json)]
    if args.languages:
        command += ["--languages", args.languages]
    if args.revision:
        command += ["--revision", args.revision]
    plan["mmmlu"] = command
    return [plan[task] for task in args.tasks]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hugging Face ID or local checkpoint path")
    parser.add_argument("--model-id", help="Canonical ID for calibration when --model is a local path")
    parser.add_argument("--revision", help="Model revision; defaults to the recorded Qwen3-14B revision for that family")
    parser.add_argument("--variant", choices=("original_bf16", "heal_final"), default="heal_final")
    parser.add_argument("--heal-config-json", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--dataset-json", type=Path, help="Optional preselected MMMLU rows")
    parser.add_argument("--languages", default="", help="Optional comma-separated MMMLU language subset")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.revision is None and (args.model_id or args.model) == "Qwen/Qwen3-14B":
        args.revision = "40c069824f4251a91eefaf281ebe4c544efd3e18"
    args.output = args.output.resolve()
    if Path(args.model).exists():
        args.model = str(Path(args.model).resolve())
    if args.dataset_json:
        args.dataset_json = args.dataset_json.resolve()
    runtime = (load_final_config(args.model_id or args.model, args.heal_config_json)
               if args.variant == "heal_final" else None)
    version_name = "VLLM_ORIGINAL" if args.variant == "original_bf16" else "VLLM_HEAL"
    # The final HEAL quality campaign used the independent split-GEMM path.
    quality_env = {"HEAL_FUSED_STACKED_MAX_M": "0"} if runtime else {}
    planned = commands(args)
    manifest_data = {"model": args.model, "variant": args.variant,
                     "version_name": version_name, "heal_config": runtime,
                     "commands": planned, "quality_env": quality_env}
    if args.dry_run:
        print(json.dumps(manifest_data, indent=2))
        return
    env = clear_env(dict(os.environ))
    if runtime:
        env.update(runtime["env"])
    env.update({"VLLM_VERSION_NAME": version_name, "VLLM_FLOAT32_MATMUL_PRECISION": "highest",
                "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "0", "VLLM_DISABLE_COMPILE_CACHE": "1",
                "VLLM_DISABLE_CUDA_GRAPH": "1", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"})
    env.update(quality_env)
    env["PYTHONPATH"] = str(ROOT / "vllm") + os.pathsep + env.get("PYTHONPATH", "")
    manifest = args.output / "run.json"
    args.output.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(manifest_data, indent=2) + "\n")
    work = args.output / "work"
    work.mkdir(exist_ok=True)
    for command in planned:
        print(shlex.join(command), flush=True)
        subprocess.run(command, env=env, check=True, cwd=work)


if __name__ == "__main__":
    main()
