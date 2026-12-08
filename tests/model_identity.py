# SPDX-License-Identifier: Apache-2.0
"""Model and tokenizer snapshots used by the final HEAL campaign."""

from pathlib import Path


REVISIONS = {
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "Qwen/Qwen3-14B": "40c069824f4251a91eefaf281ebe4c544efd3e18",
    "Qwen/Qwen3-32B": "9216db5781bf21249d130ec9da846c4624c16137",
    "meta-llama/Llama-3.1-8B-Instruct": "0e9e39f249a16976918f6564b8830bc894c89659",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B": "1df8507178afcc1bef68cd8c393f61a886323761",
}


def revision_for(model: str) -> str | None:
    if model in REVISIONS:
        return REVISIONS[model]
    path = Path(model)
    if path.parent.name == "snapshots" and len(path.name) == 40:
        return path.name
    return None


def metadata(model: str, config: dict | None = None) -> dict:
    loading = llm_kwargs(model, config)
    return {"model_revision": loading.get("revision"),
            "tokenizer_revision": loading.get("tokenizer_revision")}


def llm_kwargs(model: str, config: dict | None = None) -> dict:
    config = config or {}
    revision = config.get("model_revision") or revision_for(model)
    tokenizer_revision = config.get("tokenizer_revision") or revision
    return {key: value for key, value in
            (("revision", revision), ("tokenizer_revision", tokenizer_revision))
            if value is not None}


def tokenizer_kwargs(model: str, config: dict | None = None) -> dict:
    revision = llm_kwargs(model, config).get("tokenizer_revision")
    return {"revision": revision} if revision is not None else {}


def tokenizer_snapshot(model: str) -> str:
    """Resolve the serving client's tokenizer at the fixed model revision."""
    if model not in REVISIONS:
        return model
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=model, revision=REVISIONS[model],
        allow_patterns=["tokenizer*", "vocab.*", "merges.txt", "config.json",
                        "special_tokens_map.json", "added_tokens.json", "chat_template*"],
    )
