# SPDX-License-Identifier: Apache-2.0
"""MCR-Bench adapter for final-hidden MSE and flip-rate-analysis runs."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MCR_ROOT = ROOT / "MCR-Bench"
FINAL_HIDDEN_RUNNER = ROOT / "tests" / "final-hidden-mse" / "run.py"
FLIP_RATE_RUNNER = ROOT / "tests" / "flip-rate-analysis" / "run.py"
PROTOCOL_RUNNER = Path(__file__).with_name("protocol.py")

DOMAIN_DATASETS = {
    "all": MCR_ROOT / "combined_mcr_bench.jsonl",
    "medical": MCR_ROOT / "med_data" / "combined_med_data.jsonl",
    "legal": MCR_ROOT / "legal_data" / "combined_legal_data.jsonl",
    "finance": MCR_ROOT / "financial_data" / "combined_financial_data.jsonl",
}

# MCR-Bench table scope mirrors the reported precision and HEAL configurations.
# Full HEAL uses compensation on every layer.
TABLE_PREFILL_MODES = [
    "original_bf16_prefill",
    "original_fp16_prefill",
    "layercast_tf32_prefill",
    "layercast_fp32_prefill",
    "heal_base_prefill",
    "heal_plus_prefill",
    "heal_plus_plus_prefill",
    "heal_full_prefill",
]
TABLE_FLIP_MODES = [
    "original_bf16_generate",
    "original_fp16_generate",
    "layercast_tf32_generate",
    "layercast_fp32_generate",
    "heal_base_generate",
    "heal_plus_generate",
    "heal_plus_plus_generate",
    "heal_full_generate",
]


def utc_timestamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def model_args(args: argparse.Namespace) -> list[str]:
    if args.all_models:
        return ["--all-models"]
    if args.models:
        return ["--models", *args.models]
    if args.model:
        return ["--model", args.model]
    return []


def common_precision_args(args: argparse.Namespace) -> list[str]:
    out: list[str] = []
    if args.heal_skip_qkv_quant_layers:
        out += ["--heal-skip-qkv-quant-layers", args.heal_skip_qkv_quant_layers]
    if args.heal_config_json:
        out += ["--heal-config-json", str(args.heal_config_json)]
    if args.heal_policy_json:
        out += ["--heal-policy-json", str(args.heal_policy_json)]
    return out


def domain_scoped_dir(base: Path | None, args: argparse.Namespace, domain: str) -> Path | None:
    if base is None:
        return None
    if len(args.domains) > 1:
        return base / domain
    return base


def generation_dir_for_domain(args: argparse.Namespace, domain: str) -> Path | None:
    return domain_scoped_dir(args.generation_dir, args, domain)


def reference_generation_dir_for_domain(args: argparse.Namespace, domain: str) -> Path | None:
    if args.reference_generation_dir is not None:
        return domain_scoped_dir(args.reference_generation_dir, args, domain)
    return generation_dir_for_domain(args, domain)


def final_hidden_cmd(
    args: argparse.Namespace, *, domain: str, run_id: str,
    stage: str | None = None, limit: int | None = None,
) -> list[str]:
    cmd = [
        sys.executable,
        str(FINAL_HIDDEN_RUNNER),
        "--run-id",
        f"{run_id}_{domain}_final_hidden_mse",
        "--subset-file",
        str(ROOT / "tests/mcr-bench/data/mse_questions.jsonl"
            if args.reference_protocol == "paper" else DOMAIN_DATASETS[domain]),
        "--dataset-kind",
        "mcr-bench",
        "--mcr-max-source-chars",
        str(args.mcr_max_source_chars),
        "--max-new-tokens",
        str(args.max_new_tokens),
    ]
    generation_dir = generation_dir_for_domain(args, domain)
    if generation_dir is not None:
        cmd += ["--generation-dir", str(generation_dir)]
    cmd += [
        "--generation-token-budget",
        str(args.max_new_tokens),
        "--replay-generated-token-limit",
        str(args.max_new_tokens),
    ]
    if limit is None:
        limit = args.limit if args.limit is not None else args.mse_limit
    cmd += ["--limit", str(limit)]
    cmd += ["--prefill-modes", *(args.prefill_modes or TABLE_PREFILL_MODES)]
    selected_stage = stage or args.stage
    if selected_stage:
        cmd += ["--stage", selected_stage]
    if args.resume or stage == "replay":
        cmd += ["--resume"]
    return cmd + model_args(args) + common_precision_args(args)


def flip_rate_cmd(args: argparse.Namespace, *, domain: str, run_id: str) -> list[str]:
    reference_dir = reference_generation_dir_for_domain(args, domain)
    if reference_dir is None:
        reference_dir = (
            ROOT
            / "output"
            / "final-hidden-mse"
            / f"{run_id}_{domain}_final_hidden_mse"
            / "generation_artifacts"
        )
    cmd = [
        sys.executable,
        str(FLIP_RATE_RUNNER),
        "--run-id",
        f"{run_id}_{domain}_flip_rate",
        "--reference-generation-dir",
        str(reference_dir),
        "--answer-parser",
        "mcr-bench",
        "--max-new-tokens",
        str(args.max_new_tokens),
    ]
    cmd += ["--generation-token-budget", str(args.max_new_tokens)]
    cmd += ["--generation-batch-size", str(args.generation_batch_size)]
    cmd += ["--generation-gpu-memory-utilization", str(args.generation_gpu_memory_utilization)]
    limit = args.limit if args.limit is not None else args.flip_limit
    cmd += ["--limit", str(limit)]
    cmd += ["--modes", *(args.modes or TABLE_FLIP_MODES)]
    if args.resume:
        cmd += ["--resume"]
    return cmd + model_args(args) + common_precision_args(args)


def run_or_print(cmd: list[str], *, dry_run: bool) -> None:
    print(" ".join(cmd), flush=True)
    if not dry_run:
        subprocess.run(cmd, cwd=ROOT, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run final-hidden MSE and flip-rate-analysis on MCR-Bench."
    )
    parser.add_argument(
        "--task",
        choices=["all", "final-hidden-mse", "flip-rate-analysis"],
        default="all",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=sorted(DOMAIN_DATASETS),
        default=["all"],
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--reference-protocol", choices=["paper", "fresh-full-fp32"], default="paper",
                        help="Use the fixed paper reference or generate a fresh FP32 reference.")
    parser.add_argument("--model")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--all-models", action="store_true")
    parser.add_argument("--limit", type=int, help="Override both limits for a small smoke run.")
    parser.add_argument("--mse-limit", type=int, default=100)
    parser.add_argument("--flip-limit", type=int, default=4500)
    parser.add_argument("--stage", choices=["all", "generate", "replay"])
    parser.add_argument("--generation-dir", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument(
        "--prefill-modes",
        "--final-hidden-modes",
        nargs="+",
        dest="prefill_modes",
    )
    parser.add_argument("--modes", "--flip-modes", nargs="+", dest="modes")
    parser.add_argument("--reference-generation-dir", type=Path)
    parser.add_argument("--generation-batch-size", type=int, default=32)
    parser.add_argument("--generation-gpu-memory-utilization", type=float, default=0.93)
    parser.add_argument("--mcr-max-source-chars", type=int, default=12000)
    parser.add_argument("--heal-skip-qkv-quant-layers")
    parser.add_argument("--heal-config-json", type=Path,
                        default=ROOT / "tests/configs/heal_final.json")
    parser.add_argument("--heal-policy-json", type=Path,
                        default=ROOT / "tests/configs/heal_attn_skip.json")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_id = args.run_id or f"mcr_bench_{utc_timestamp()}"
    missing = [domain for domain in args.domains if not DOMAIN_DATASETS[domain].exists()]
    if missing:
        raise FileNotFoundError(
            "missing MCR-Bench dataset(s): "
            + ", ".join(str(DOMAIN_DATASETS[domain]) for domain in missing)
        )
    if args.reference_protocol == "paper":
        if args.domains != ["all"]:
            raise ValueError("The paper protocol fixes the combined 4500-question dataset; use fresh-full-fp32 for domains")
        # The fixed answer anchor and the 100-question hidden reference are distinct inputs.
        if args.reference_generation_dir is not None:
            raise ValueError("paper materializes its checked-in answer reference; --reference-generation-dir is for fresh-full-fp32")
        answer_dir = ROOT / "output" / "mcr-bench" / run_id / "paper_answer_reference"
        import protocol
        selected = (list(protocol.MODELS) if args.all_models else
                    args.models or [args.model or "qwen3-8b"])
        cmd = [sys.executable, str(PROTOCOL_RUNNER), "prepare-prompts", "--output-dir", str(answer_dir),
               "--models", *selected]
        run_or_print(cmd, dry_run=args.dry_run)
        args.reference_generation_dir = answer_dir
        if args.task in {"all", "final-hidden-mse"}:
            if args.stage in {"generate", "all"}:
                raise ValueError("paper hidden is rebuilt with protocol.py rebuild-hidden; pass --stage replay")
            if args.generation_dir is None:
                args.generation_dir = ROOT / "output" / "mcr-paper-reference-hidden"
            if not args.dry_run and not args.generation_dir.is_dir():
                raise FileNotFoundError(
                    "Missing paper MSE generation hidden. On H100 run: python3 tests/mcr-bench/protocol.py "
                    f"rebuild-hidden --output-dir {args.generation_dir}; then copy that directory to each GPU")
            if not args.dry_run:
                for model in selected:
                    protocol.align_generation_tokens(protocol.label_for(model),
                                                       args.generation_dir / protocol.label_for(model))
            run_or_print(final_hidden_cmd(args, domain="all", run_id=run_id, stage="replay"), dry_run=args.dry_run)
        if args.task in {"all", "flip-rate-analysis"}:
            run_or_print(flip_rate_cmd(args, domain="all", run_id=run_id), dry_run=args.dry_run)
        return 0
    for domain in args.domains:
        if args.task == "all" and args.stage in {None, "all"}:
            # Flip evaluation needs all reference answers, while hidden replay uses
            # only the paper's smaller subset. Reuse the same generation directory.
            flip_limit = args.limit if args.limit is not None else args.flip_limit
            run_or_print(final_hidden_cmd(args, domain=domain, run_id=run_id,
                                         stage="generate", limit=flip_limit), dry_run=args.dry_run)
            run_or_print(final_hidden_cmd(args, domain=domain, run_id=run_id,
                                         stage="replay"), dry_run=args.dry_run)
        elif args.task in {"all", "final-hidden-mse"}:
            limit = None
            if args.stage == "generate":
                limit = args.limit if args.limit is not None else args.flip_limit
            run_or_print(final_hidden_cmd(args, domain=domain, run_id=run_id,
                                         limit=limit), dry_run=args.dry_run)
        if args.task in {"all", "flip-rate-analysis"}:
            run_or_print(flip_rate_cmd(args, domain=domain, run_id=run_id), dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
