#!/usr/bin/env python3
"""Recompute MCR-Bench answer agreement from saved candidate/reference token IDs."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


normalization = _module("mcr_answer_normalization", HERE / "mcr_answer_normalization.py")


paper_protocol = _module("_mcr_score_paper_protocol", HERE / "protocol.py")


def parser_module() -> Any:
    return _module("_mcr_posthoc_flip_parser", ROOT / "tests/flip-rate-analysis/run.py")


def parse_scoring_row(
    tokenizer: Any, row: dict[str, Any], parser: Any, max_new_tokens: int,
) -> dict[str, Any]:
    """Normalize terminal EOS, retaining raw length and termination semantics."""
    ids = row["generated_token_ids"]
    if int(row.get("generated_token_count", len(ids))) != len(ids):
        raise ValueError("generated_token_count differs from saved token IDs")
    kind = parser.target_kind_for_reference_row(row)
    stripped, metadata = normalization.strip_terminal_eos(tokenizer, ids)
    parsed = parser.parse_answer_text(
        parser.decode_token_ids(tokenizer, stripped),
        finish_reason=row.get("finish_reason"), token_count=len(ids),
        max_new_tokens=max_new_tokens, answer_parser="mcr-bench", target_kind=kind,
    )
    return {"normalized": parsed, "normalization": metadata}


def _keyed(rows: Sequence[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    result = {}
    for row in rows:
        position = int(row["subset_pos"])
        if position in result:
            raise ValueError(f"duplicate subset_pos {position}")
        result[position] = row
    return result


def score_rows(
    generated: Sequence[dict[str, Any]], reference: Sequence[dict[str, Any]],
    tokenizer: Any, *, max_new_tokens: int = 4096, parser: Any = None,
) -> list[dict[str, Any]]:
    """Score raw generations; cached answers and chunk-local doc_id are unused."""
    parser = parser if parser is not None else parser_module()
    references = _keyed(reference)
    scored = []
    for position, row in sorted(_keyed(generated).items()):
        if position not in references:
            raise ValueError(f"missing reference at subset_pos {position}")
        ref = references[position]
        for field in ("original_index", "id", "prompt_token_ids"):
            if row.get(field) != ref.get(field):
                raise ValueError(f"candidate/reference {field} mismatch at {position}")
        candidate = parse_scoring_row(tokenizer, row, parser, max_new_tokens)
        if ref.get("paper_reference_protocol") is not None:
            frozen = paper_protocol.paper_answer_for_row(ref)
            anchor = {"normalized": frozen,
                      "normalization": {"changed": False, "reference_kind": "frozen-paper-answer"}}
        else:
            anchor = parse_scoring_row(tokenizer, ref, parser, max_new_tokens)
        answer, ref_answer = candidate["normalized"], anchor["normalized"]
        kind = parser.target_kind_for_reference_row(row)
        target = row.get("target") if row.get("target") is not None else ref.get("target")
        gold = parser.normalize_mcr_answer(target, target_kind=kind) if target is not None else None
        scored.append({
            "subset_pos": position, "original_index": row.get("original_index"), "id": row.get("id"),
            "model": row.get("model"), "mode": row.get("mode"), "target_kind": kind,
            "generated_token_count": len(row["generated_token_ids"]),
            "reference_generated_token_count": len(ref["generated_token_ids"]),
            "finish_reason": row.get("finish_reason"), "reference_finish_reason": ref.get("finish_reason"),
            **{key: answer[key] for key in ("answer", "parse_status", "parse_source", "hit_max_length")},
            "reference_answer": ref_answer["answer"], "reference_parse_status": ref_answer["parse_status"],
            "reference_hit_max_length": ref_answer["hit_max_length"],
            "answer_flip": answer["answer"] != ref_answer["answer"],
            "target": gold, "gold_correct": answer["answer"] != "F" and answer["answer"] == gold
            if gold is not None else None,
            "answer_normalization": candidate["normalization"],
            "reference_answer_normalization": anchor["normalization"],
        })
    return scored


def summarize_score_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    docs = len(rows)
    flips = sum(row["answer_flip"] for row in rows)
    valid = [row for row in rows if row["reference_answer"] != "F"]
    valid_flips = sum(row["answer_flip"] for row in valid)
    gold = [row for row in rows if row["gold_correct"] is not None]
    return {
        "docs": docs, "reference_status": "available",
        "generated_tokens": sum(row["generated_token_count"] for row in rows),
        "reference_generated_tokens": sum(row["reference_generated_token_count"] for row in rows),
        "answer_flip_count": flips, "answer_flip_rate": flips / docs if docs else None,
        "valid_reference_rows": len(valid), "valid_reference_flip_count": valid_flips,
        "valid_reference_flip_rate": valid_flips / len(valid) if valid else None,
        "max_length_count": sum(row["hit_max_length"] for row in rows),
        "parse_fail_count": sum(row["parse_status"] == "parse_failed" for row in rows),
        "answer_f_count": sum(row["answer"] == "F" for row in rows),
        "reference_f_count": sum(row["reference_answer"] == "F" for row in rows),
        "answer_counts": dict(Counter(row["answer"] for row in rows)),
        "gold_rows": len(gold), "gold_correct_count": sum(row["gold_correct"] for row in gold),
        "gold_accuracy": sum(row["gold_correct"] for row in gold) / len(gold) if gold else None,
        "answer_normalization": normalization.NORMALIZATION_VERSION,
        "normalization_counts": {
            "candidate_rows_with_terminal_eos": sum(row["answer_normalization"]["changed"] for row in rows),
            "reference_rows_with_terminal_eos": sum(row["reference_answer_normalization"]["changed"] for row in rows),
        },
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate", type=Path, required=True, help="Candidate generated_tokens.jsonl")
    ap.add_argument("--reference", type=Path, required=True, help="FP32 generation or protocol.py materialized paper reference generated_tokens.jsonl")
    ap.add_argument("--tokenizer", "--model", dest="tokenizer", required=True)
    ap.add_argument("--revision", help="Tokenizer revision used to generate the saved token IDs")
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--output", type=Path, required=True, help="Separate summary JSON")
    ap.add_argument("--rows-output", type=Path, help="Optional per-question scores as JSONL")
    args = ap.parse_args()
    inputs = {args.candidate.resolve(), args.reference.resolve()}
    if any(path and path.resolve() in inputs for path in (args.output, args.rows_output)):
        ap.error("Scoring outputs must differ from generation input files")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision, local_files_only=True)
    rows = score_rows(read_jsonl(args.candidate), read_jsonl(args.reference), tokenizer,
                      max_new_tokens=args.max_new_tokens)
    payload = {"candidate": str(args.candidate), "reference": str(args.reference),
               "tokenizer": args.tokenizer, "tokenizer_revision": args.revision,
               "max_new_tokens": args.max_new_tokens, "summary": summarize_score_rows(rows)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.rows_output:
        args.rows_output.parent.mkdir(parents=True, exist_ok=True)
        args.rows_output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
