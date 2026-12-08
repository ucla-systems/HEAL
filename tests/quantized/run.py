#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run one of the paper's ten W4A16 checkpoints, one explicit phase at a time."""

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
sys.path.insert(0, str(ROOT / "tests"))
from heal_config import DEFAULT_CONFIG, clear_env, load_final_config
from model_identity import revision_for

CHECKPOINTS = json.loads((HERE / "checkpoints.json").read_text())
RUNNER = ROOT / "tests" / "final-hidden-mse" / "run.py"


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def tokenizer_for(args, checkpoint: dict) -> dict:
    mapping = args.output / "tokenizer.json"
    if not args.tokenizer and not args.tokenizer_revision and mapping.is_file():
        selected = json.loads(mapping.read_text())[checkpoint["base_label"]]
        if isinstance(selected, dict):
            return selected
    model = args.tokenizer or checkpoint["base_model"]
    local = Path(model).exists()
    if local:
        model = str(Path(model).resolve())
    revision = args.tokenizer_revision or revision_for(model)
    return {"id": model, "revision": revision}


def chunk_ranges(base: str, reference: bool) -> list[tuple[int, int]]:
    # Same first-200/rest split and balanced chunk sizes as the final campaign.
    if reference:
        first = 50 if "32B" in base else 100 if "14B" in base else 200
        rest = 100 if "32B" in base else 200 if "14B" in base else 360
    else:
        first, rest = 200, 180
    result = []
    for lo, hi, size in ((0, 200, first), (200, 1273, rest)):
        count = (hi - lo + size - 1) // size
        step = (hi - lo + count - 1) // count
        result += [(start, min(start + step, hi)) for start in range(lo, hi, step)]
    return result


def runtime_for(args, checkpoint: dict) -> dict | None:
    if args.stage not in {"heal", "mse-heal"}:
        return None
    # Quantized FP16 norm weights must not be rounded to BF16. Keep this opt-in
    # in a shared-schema preset, not an inherited shell variable clear_env drops.
    payload = json.loads(args.heal_config_json.read_text())
    payload.setdefault("env", {})["HEAL_NORM_WEIGHT_KEEP_FP16"] = "1"
    preset = args.output / "heal_quantized.json"
    if args.dry_run:
        runtime = load_final_config(checkpoint["base_model"], args.heal_config_json)
        runtime["env"]["HEAL_NORM_WEIGHT_KEEP_FP16"] = "1"
        runtime["quantized_preset"] = str(preset)
        return runtime
    write_json(preset, payload)
    runtime = load_final_config(checkpoint["base_model"], preset)
    return runtime


def mode(kind: str, output: Path, runtime: dict | None) -> dict:
    reference, heal = kind == "fp32", kind == "healfull"
    result = {
        "attention_backend": "TRITON_ATTN", "dtype": "float32" if reference else "float16",
        "heal_mode": "full" if heal else None, "significand_bits": None, "tf32": False,
        "version": "VLLM_LAYERCAST" if reference else "VLLM_HEAL" if heal else "VLLM_ORIGINAL",
        "name": "reference_layercast_fp32_generate" if reference else "heal_full_generate" if heal else "w4a16_fp16_generate",
        "setting": "layercast_fp32" if reference else "heal_full" if heal else "native_fp16",
        "mode_dir": str(output),
    }
    if runtime:
        result["heal_config"] = runtime
    return result


def generation_jobs(args, checkpoint: dict, runtime: dict | None) -> list[tuple[list[str], Path, dict]]:
    kind = {"reference": "fp32", "native": "w4a16", "heal": "healfull"}[args.stage]
    base = checkpoint["base_label"]
    prompt_file = args.output / "prompts" / f"{base}.prompt_records.jsonl"
    rows = None
    if not args.dry_run:
        with prompt_file.open() as handle:
            rows = list(handle)
        if len(rows) != 1273:
            raise ValueError("Prepare the full 1273 MedQA prompt records first")
    jobs = []
    for index, (start, stop) in enumerate(chunk_ranges(base, kind == "fp32")):
        directory = args.output / "runs" / args.combo / kind / f"chunk_{index:02d}"
        output = directory / "output"
        cfg = {
            "canonical_model_id": checkpoint["quantized_model"], "dataset_kind": "medqa",
            "engine_max_num_seqs": 64, "fixed_prompt_records": str(directory / "prompt_records.jsonl"),
            "generated_path": str(output / "generated_tokens.jsonl"), "generation_batch_size": stop - start,
            "generation_enforce_eager": True, "generation_token_budget": 4096 if kind == "fp32" else 8192,
            "generation_use_token_prompts": True, "gpu_memory_utilization": (0.95 if "32B" in base else 0.93) if kind == "fp32" else 0.9,
            "keep_generation_trace_batches": False, "limit": stop - start, "max_model_len": "auto",
            "max_new_tokens": 4096, "mode": mode(kind, output, runtime),
            "model_id": str(args.quant_model if kind == "w4a16" else args.dense_model),
            "model_label": args.combo, "model_revision": checkpoint["revision"],
            "tokenizer_id": args.tokenizer_identity["id"], "tokenizer_revision": args.tokenizer_identity["revision"],
            "output_dir": str(output), "replay_generated_token_limit": 4096,
            "replay_manifest_path": str(output / "replay_manifest.jsonl"),
            "replay_positions_path": str(output / "replay_positions.csv"),
            "result_path": str(output / "worker_result.json"), "save_generation_hidden": kind == "fp32" and stop <= 200,
            "seed": 0, "self_circulation_trim": False, "subset_file": str(directory / "prompt_records.jsonl"),
            "trust_remote_code": True,
            "chunk": {"index": index, "run_pos_start": start, "run_pos_stop": stop, "medqa200": stop <= 200},
        }
        config_path = directory / "worker_config.json"
        if rows is not None:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "prompt_records.jsonl").write_text("".join(rows[start:stop]))
            output.mkdir(parents=True, exist_ok=True)
        jobs.append(([sys.executable, str(RUNNER), "--worker", "generate", "--config", str(config_path)], config_path, cfg))
    return jobs


def replay_job(args, checkpoint: dict, runtime: dict | None) -> tuple[list[str], Path, dict]:
    kind = "healfull" if args.stage == "mse-heal" else "w4a16"
    root = args.output / "mse" / args.combo
    reference = root / "ref"
    if not args.dry_run:
        reference.mkdir(parents=True, exist_ok=True)
        (reference / "hidden_states").mkdir(exist_ok=True)
        manifests, positions = [], []
        for directory in sorted((args.output / "runs" / args.combo / "fp32").glob("chunk_*")):
            config = json.loads((directory / "worker_config.json").read_text())
            if not config["chunk"]["medqa200"]:
                continue
            output = directory / "output"
            if not (output / "worker_result.json").exists():
                raise ValueError("Finish the FP32 reference phase before MSE replay")
            manifests.extend((output / "replay_manifest.jsonl").read_text().splitlines())
            lines = (output / "replay_positions.csv").read_text().splitlines()
            positions.extend(lines if not positions else lines[1:])
            for hidden in (output / "hidden_states").iterdir():
                target = reference / "hidden_states" / hidden.name
                if not target.exists():
                    target.symlink_to(hidden.resolve())
        if len(manifests) != 200:
            raise ValueError(f"Expected 200 reference documents, found {len(manifests)}")
        (reference / "replay_manifest.jsonl").write_text("\n".join(manifests) + "\n")
        (reference / "replay_positions.csv").write_text("\n".join(positions) + "\n")
    directory = root / kind
    output = directory / f"{kind}_prefill"
    chosen = mode(kind, output, runtime)
    chosen["name"] = "heal_full_prefill" if kind == "healfull" else "w4a16_fp16_prefill"
    cfg = {
        "model_arg": args.combo, "model_id": str(args.dense_model if kind == "healfull" else args.quant_model),
        "model_label": args.combo, "mode": chosen, "mode_dir": str(output),
        "model_revision": checkpoint["revision"],
        "tokenizer_id": args.tokenizer_identity["id"], "tokenizer_revision": args.tokenizer_identity["revision"],
        "replay_manifest_path": str(reference / "replay_manifest.jsonl"),
        "batch_manifest_path": str(directory / "batch_manifest.jsonl"),
        "max_model_len": "auto", "prefill_batch_size": 2, "prefill_token_budget": 6000,
        "gpu_memory_utilization": 0.86, "generation_gpu_memory_utilization": 0.93,
        "replay_gpu_memory_utilization": 0.86, "trust_remote_code": True, "seed": 0,
        "keep_trace_batches": False, "replay_top_k": 100, "result_path": str(output / "worker_result.json"),
        "reference_hidden_dir": str(reference / "hidden_states"), "metrics_path": str(directory / "metrics.json"),
    }
    path = directory / "replay_config.json"
    return [sys.executable, str(HERE / "replay.py"), str(path)], path, cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", choices=sorted(CHECKPOINTS), required=True)
    parser.add_argument("--stage", choices=["prepare", "reference", "native", "heal", "mse-native", "mse-heal", "score"], required=True)
    parser.add_argument("--quant-model", type=Path, help="Local quantized snapshot at checkpoints.json's fixed revision")
    parser.add_argument("--dense-model", type=Path, help="Destination for prepare; dense checkpoint for subsequent phases")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--heal-config-json", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset-dir", type=Path, default=HERE / "data")
    parser.add_argument("--tokenizer", help="Base-model tokenizer ID/path; defaults to canonical base model")
    parser.add_argument("--tokenizer-revision", help="Explicit revision for a custom remote tokenizer")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    checkpoint = CHECKPOINTS[args.combo]
    if args.stage != "score" and (args.quant_model is None or args.dense_model is None):
        parser.error("--quant-model and --dense-model are required outside the score phase")
    args.output = args.output.resolve()
    if args.quant_model:
        args.quant_model = args.quant_model.resolve()
        args.dense_model = args.dense_model.resolve()
    args.heal_config_json = args.heal_config_json.resolve()
    args.tokenizer_identity = tokenizer_for(args, checkpoint)
    runtime = runtime_for(args, checkpoint)
    jobs = []
    if args.stage == "prepare":
        mapping = args.output / "tokenizer.json"
        if not args.dry_run:
            previous = json.loads(mapping.read_text()) if mapping.is_file() else {}
            write_json(mapping, {**previous, checkpoint["base_label"]: args.tokenizer_identity})
        densify = [sys.executable, str(HERE / "densify.py"), str(args.quant_model), str(args.dense_model),
                   "--tokenizer", args.tokenizer_identity["id"]]
        if args.tokenizer_identity["revision"]:
            densify += ["--tokenizer-revision", args.tokenizer_identity["revision"]]
        commands = [
            densify,
            [sys.executable, str(HERE / "build_prompts.py"), str(ROOT), str(args.dataset_dir), str(args.output / "prompts"), str(mapping)],
        ]
    elif args.stage == "score":
        commands = [[sys.executable, str(HERE / "score.py"), str(args.output / "runs"), str(args.output / "mse"), str(args.output / "score.json")]]
    else:
        jobs = [replay_job(args, checkpoint, runtime)] if args.stage.startswith("mse-") else generation_jobs(args, checkpoint, runtime)
        commands = [command for command, _, _ in jobs]
    if args.dry_run:
        print(json.dumps({"checkpoint": checkpoint, "tokenizer": args.tokenizer_identity,
                          "heal_config": runtime, "commands": commands,
                          "worker_configs": [config for _, _, config in jobs]}, indent=2))
        return
    env = clear_env(dict(os.environ))
    env.pop("VLLM_LAYERCAST_FORCE_FP32", None)
    env.pop("VLLM_LAYERCAST_STORAGE_DTYPE", None)
    env.update({"VLLM_FLOAT32_MATMUL_PRECISION": "highest", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "0",
                "VLLM_ENABLE_V1_MULTIPROCESSING": "0"})
    if args.stage == "reference":
        env["VLLM_LAYERCAST_STORAGE_DTYPE"] = "float16"
    if runtime:
        env.update(runtime["env"])
    env["PYTHONPATH"] = str(ROOT / "vllm") + os.pathsep + env.get("PYTHONPATH", "")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"checkpoint": checkpoint, "tokenizer": args.tokenizer_identity,
                "heal_config": runtime, "commands": commands}
    write_json(args.output / f"{args.combo}_{args.stage}.json", manifest)
    for _, path, config in jobs:
        write_json(path, config)
    for command in commands:
        print(shlex.join(command), flush=True)
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
