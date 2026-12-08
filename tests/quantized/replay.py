#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Thin adapter to the canonical final-hidden replay and MSE computation."""

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    config = json.loads(Path(sys.argv[1]).read_text())
    sys.path[:0] = [str(ROOT / "tests/final-hidden-mse"), str(ROOT / "tests")]
    spec = importlib.util.spec_from_file_location("_quantized_final_hidden", ROOT / "tests/final-hidden-mse/run.py")
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)
    common = runner.common
    rows = common.read_jsonl(Path(config["replay_manifest_path"]))
    batches = common.build_batch_manifest(rows, batch_size=config["prefill_batch_size"], token_budget=config["prefill_token_budget"])
    common.write_jsonl(Path(config["batch_manifest_path"]), batches)
    Path(config["mode_dir"]).mkdir(parents=True, exist_ok=True)
    runner.worker_prefill(config)
    metrics = common.compute_hidden_mse(
        reference_hidden_dir=Path(config["reference_hidden_dir"]),
        candidate_hidden_dir=Path(config["mode_dir"]) / "hidden_states",
        replay_rows=rows, data_dir=Path(config["metrics_path"]).parent / "data",
        mode_name=config["mode"]["name"],
    )
    common.write_json(Path(config["metrics_path"]), {"model_label": config["model_label"], "metrics": metrics,
                                                    "heal_config": config["mode"].get("heal_config")})


if __name__ == "__main__":
    main()
