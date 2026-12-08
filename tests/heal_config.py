# SPDX-License-Identifier: Apache-2.0
"""Shared calibration and runtime settings for the paper's full HEAL configuration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "tests" / "configs" / "heal_final.json"
FINAL_MODES = {"heal_full", "heal_full_prefill", "heal_full_generate"}
SKIP_KEYS = (
    "HEAL_SKIP_QKV_QUANT_LAYERS",
)
CALIBRATION_KEYS = ("HEAL_KV_KEY_CENTERS", "HEAL_KV_CHANNEL_SCALES")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clear_env(env: dict[str, str]) -> dict[str, str]:
    """Prevent settings from an earlier HEAL case leaking into another case."""
    return {
        key: value
        for key, value in env.items()
        if not key.startswith(("HEAL_", "VLLM_HEAL_"))
    }


def load_final_config(
    model_id: str, path: str | Path | None = None, *, profile: str = "numerical",
) -> dict[str, Any]:
    config_path = Path(path or DEFAULT_CONFIG).expanduser()
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config_path = config_path.resolve()
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    model = payload["models"][model_id]
    env = {**payload.get("env", {}), **model.get("env", {})}
    for prefix in CALIBRATION_KEYS:
        calibration = Path(env[f"{prefix}_FILE"]).expanduser()
        if not calibration.is_absolute():
            # Paths in the checked-in preset are relative to the repository.
            calibration = ROOT / calibration
        calibration = calibration.resolve()
        env[f"{prefix}_FILE"] = str(calibration)
    for key in SKIP_KEYS:
        env[key] = ""
    if profile == "numerical":
        # Numerical and quality runs use BLASLt with exact FP16 splitting.
        env.update({
            "HEAL_FUSED_PAIR_GEMM": "0",
            "HEAL_FUSED_PRESPLIT_NORM": "0",
            "HEAL_FUSED_EXACT_SPLIT": "1",
        })
    return {
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "model_id": model_id,
        "profile": profile,
        "env": env,
    }


def for_mode(
    model_id: str,
    mode_name: str,
    path: str | Path | None = None,
    *,
    profile: str = "numerical",
) -> dict[str, Any] | None:
    if mode_name not in FINAL_MODES:
        return None
    return load_final_config(model_id, path, profile=profile)


def apply_env(env: dict[str, str], mode: dict[str, Any]) -> dict[str, str]:
    runtime = mode.get("heal_config")
    if runtime is not None:
        env.update(runtime["env"])
    return env
