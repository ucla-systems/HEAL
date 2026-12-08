#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Materialize the 1273 fixed MedQA prompts using explicit base tokenizers."""
import json
from pathlib import Path
import sys


def load_tokenizer(specification):
    from transformers import AutoTokenizer
    from model_identity import tokenizer_kwargs
    selected = specification if isinstance(specification, dict) else {"id": specification}
    identifier = selected["id"]
    kwargs = tokenizer_kwargs(identifier, {"tokenizer_revision": selected.get("revision")})
    tokenizer = AutoTokenizer.from_pretrained(identifier, trust_remote_code=True, **kwargs)
    return tokenizer, {"id": identifier, "revision": kwargs.get("revision")}


def main():
    root, data, output = (Path(value) for value in sys.argv[1:4])
    sys.path[:0] = [str(root / "tests/final-hidden-mse"), str(root / "tests")]
    import common
    models = json.loads(Path(sys.argv[4]).read_text())
    test = [json.loads(line) for line in (data / "test.json").read_text().splitlines()]
    subset = [json.loads(line) for line in (data / "medqa_test_stratified_random200_seed20260503.jsonl").read_text().splitlines()]
    order = [row["original_index"] for row in subset]
    selected = set(order)
    order += [i for i in range(len(test)) if i not in selected]
    if sorted(order) != list(range(1273)):
        raise ValueError("Expected the complete fixed 1273 MedQA documents")
    output.mkdir(parents=True, exist_ok=True)
    for label, specification in models.items():
        tokenizer, identity = load_tokenizer(specification)
        maximum = 0
        with (output / f"{label}.prompt_records.jsonl").open("w") as handle:
            for position, index in enumerate(order):
                row = dict(test[index], subset_pos=position, original_index=index)
                _, ids = common.chat_prompt_and_ids(tokenizer, common.messages_for_row(row, dataset_kind="medqa"))
                maximum = max(maximum, len(ids))
                handle.write(json.dumps({"dataset_kind": "medqa", "doc_id": index, "subset_pos": position,
                    "original_index": index, "id": row["id"], "in_medqa200": index in selected,
                    "target": "ABCD"[int(row["label"])], "target_kind": "medqa", "source_row": row,
                    "prompt_token_count": len(ids), "prompt_token_ids": ids}) + "\n")
        (output / f"{label}.tokenizer.json").write_text(json.dumps(identity, indent=2) + "\n")
        print(label, "ok", maximum, identity)


if __name__ == "__main__":
    main()
