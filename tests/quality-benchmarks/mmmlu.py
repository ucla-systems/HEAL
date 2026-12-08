#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the Qwen3 Technical Report MMMLU protocol with vLLM.

This evaluates the 13 OpenAI MMMLU translations used by Qwen3 (Yoruba is
excluded) plus the original English MMLU.  A single deterministic 10% sample
of the 14,042 aligned test rows is reused for every language and variant.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path



LETTERS = ("A", "B", "C", "D")
SCORING_RULE_VERSION = "mmmlu_choice_unicode_word_boundary_v2"
OPENAI_MMMLU_REVISION = "038c7808122969ead7456361af05cb8f47d247f8"
ENGLISH_MMLU_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
LANGUAGES = {
    "en": None,
    "ar": "AR_XY",
    "bn": "BN_BD",
    "de": "DE_DE",
    "es": "ES_LA",
    "fr": "FR_FR",
    "hi": "HI_IN",
    "id": "ID_ID",
    "it": "IT_IT",
    "ja": "JA_JP",
    "ko": "KO_KR",
    "pt": "PT_BR",
    "sw": "SW_KE",
    "zh": "ZH_CN",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--variant", default="heal_final")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--summary-only", action="store_true", help="Merge completed language JSONL files without loading a model")
    parser.add_argument("--indices-path", type=Path, default=Path(__file__).with_name("mmmlu_indices.json"))
    parser.add_argument("--sample-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-model-len", type=int, default=40960)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.93)
    parser.add_argument("--attention-backend", default="TRITON_ATTN")
    parser.add_argument("--languages", default="")
    parser.add_argument("--dataset-json", "--rows-json", dest="rows_json", type=Path, help="Optional preselected rows JSON; otherwise download pinned MMMLU and sample by the frozen indices")
    parser.add_argument("--dump-rows", type=Path)
    return parser.parse_args()


def english_row(row: dict) -> tuple[str, list[str], str, str]:
    return (
        row["question"],
        [str(choice) for choice in row["choices"]],
        LETTERS[int(row["answer"])],
        row["subject"],
    )


def translated_row(row: dict) -> tuple[str, list[str], str, str]:
    return (
        row["Question"],
        [str(row[letter]) for letter in LETTERS],
        row["Answer"],
        row["Subject"],
    )


def question_prompt(question: str, choices: list[str]) -> str:
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, choices))
    return (
        f"{question.strip()}\n{options}\n"
        "Please respond with the correct letter (A, B, C or D) without any "
        "additional comments, only the correct letter:"
    )


def extract_choice(response: str) -> tuple[str | None, str, bool]:
    missing_think_end = "</think>" not in response
    answer = response.rsplit("</think>", 1)[-1]
    # Keep the first option marker, excluding letters inside Unicode words.
    match = re.search(r"\b([ABCD])\b", answer)
    return (match.group(1) if match else None), answer, missing_think_end


def rescore_records(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Return rescored copies and prediction/correct changes, without I/O.

    Only parser-derived fields and the scoring version are updated. The gold
    answer is used for comparison only, never for extracting the prediction.
    """
    rescored = []
    changes = []
    for position, row in enumerate(records):
        prediction, answer_text, missing_think_end = extract_choice(row["response"])
        correct = prediction == row["gold"]
        if row.get("prediction") != prediction or row.get("correct") != correct:
            changes.append({
                "record_position": position,
                "index": row.get("index"),
                "old_prediction": row.get("prediction"),
                "new_prediction": prediction,
                "old_correct": row.get("correct"),
                "new_correct": correct,
            })
        rescored.append(dict(
            row,
            prediction=prediction,
            correct=correct,
            answer_text=answer_text,
            missing_think_end=missing_think_end,
            scoring_rule_version=SCORING_RULE_VERSION,
        ))
    return rescored, changes


def read_completed(path: Path, expected: int) -> list[dict] | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if len(rows) != expected:
        raise RuntimeError(f"Refusing partial output {path}: {len(rows)} != {expected}")
    # Existing JSONL files retain their original cached scores on disk.
    return rescore_records(rows)[0]


def summarize(records_by_language: dict[str, list[dict]]) -> dict:
    per_language = {}
    all_rows = []
    for language, rows in records_by_language.items():
        rows, _ = rescore_records(rows)
        correct = sum(bool(row["correct"]) for row in rows)
        per_language[language] = {
            "correct": correct,
            "total": len(rows),
            "accuracy": correct / len(rows),
            "missing_choice": sum(row["prediction"] is None for row in rows),
            "missing_think_end": sum(row["missing_think_end"] for row in rows),
            "hit_max_tokens": sum(row["hit_max_tokens"] for row in rows),
            "mean_generated_tokens": sum(row["generated_tokens"] for row in rows) / len(rows),
        }
        all_rows.extend(rows)

    accuracies = [stats["accuracy"] for stats in per_language.values()]
    correct = sum(bool(row["correct"]) for row in all_rows)
    total = len(all_rows)
    return {
        "scoring_rule_version": SCORING_RULE_VERSION,
        "completed_languages": list(records_by_language),
        "per_language": per_language,
        "macro_accuracy": sum(accuracies) / len(accuracies),
        "micro_accuracy": correct / total,
        "correct": correct,
        "total": total,
        "stderr_micro": math.sqrt((correct / total) * (1 - correct / total) / total),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    keep = [x for x in args.languages.split(",") if x]
    if set(keep) - set(LANGUAGES):
        raise ValueError(f"Unknown languages: {set(keep) - set(LANGUAGES)}")
    summary_name = "summary" + ("_" + "_".join(keep) if keep else "")
    if args.summary_only:
        records = {}
        expected = round(14042 * args.sample_fraction)
        for language in keep or LANGUAGES:
            rows = read_completed(args.output_dir / f"{language}.jsonl", expected)
            if rows is None:
                raise RuntimeError(f"Missing completed language: {language}")
            records[language] = rows
        summary = summarize(records)
        summary["variant"] = args.variant
        (args.output_dir / f"{summary_name}.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
        return
    if not args.model:
        raise ValueError("--model is required for generation")
    if args.rows_json:
        data = json.loads(args.rows_json.read_text())
        manifest = dict(
            data["manifest"],
            variant=args.variant,
            model=args.model,
            dtype=args.dtype,
            languages_run=keep,
            scoring_rule_version=SCORING_RULE_VERSION,
        )
        (args.output_dir / f"manifest_{'_'.join(keep) or 'all'}.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        selected = {k: [tuple(r) for r in v] for k, v in data["selected"].items() if not keep or k in keep}
        sample_size = int(data["manifest"]["sample_size_per_language"])
    else:
        from datasets import load_dataset

        english = load_dataset("cais/mmlu", "all", split="test", revision=ENGLISH_MMLU_REVISION)
        total_rows = len(english)
        sample_size = round(total_rows * args.sample_fraction)
        if args.indices_path:
            indices = json.loads(args.indices_path.read_text())["indices"]
        else:
            indices = sorted(random.Random(args.seed).sample(range(total_rows), sample_size))
        if len(indices) != sample_size or min(indices) < 0 or max(indices) >= total_rows:
            raise ValueError("Invalid shared MMMLU sample indices")

        manifest = {
            "scoring_rule_version": SCORING_RULE_VERSION,
            "variant": args.variant,
            "model": args.model,
            "dtype": args.dtype,
            "seed": args.seed,
            "sample_fraction": args.sample_fraction,
            "sample_size_per_language": sample_size,
            "source_rows_per_language": total_rows,
            "languages": LANGUAGES,
            "openai_mmmlu_revision": OPENAI_MMMLU_REVISION,
            "english_mmlu_revision": ENGLISH_MMLU_REVISION,
            "english_dataset_fingerprint": english._fingerprint,
            "indices": indices,
            "protocol": {
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "max_tokens": args.max_tokens,
                "max_model_len": args.max_model_len,
                "enable_thinking": True,
                "pass_at_k": 1,
            },
        }
        (args.output_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
        )

        selected: dict[str, list[tuple[int, str, list[str], str, str]]] = {}
        for language, config in LANGUAGES.items():
            if keep and language not in keep:
                continue
            dataset = (
                english
                if language == "en"
                else load_dataset(
                    "openai/MMMLU",
                    config,
                    split="test",
                    revision=OPENAI_MMMLU_REVISION,
                )
            )
            if len(dataset) != total_rows:
                raise RuntimeError(f"{language} row count {len(dataset)} != English {total_rows}")
            adapter = english_row if language == "en" else translated_row
            selected[language] = [(index, *adapter(dataset[index])) for index in indices]

    if args.dump_rows:
        args.dump_rows.write_text(json.dumps({"manifest": manifest, "selected": selected}, ensure_ascii=False))
        print("dumped", {k: len(v) for k, v in selected.items()})
        return
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, trust_remote_code=True)
    llm = LLM(
        model=args.model,
        revision=args.revision,
        dtype=args.dtype,
        trust_remote_code=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=256,
        max_num_batched_tokens=16384,
        seed=args.seed,
        attention_backend=args.attention_backend,
        enforce_eager=True,
    )
    sampling = SamplingParams(
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    records_by_language: dict[str, list[dict]] = {}
    for language, rows in selected.items():
        output_path = args.output_dir / f"{language}.jsonl"
        completed = read_completed(output_path, sample_size)
        if completed is not None:
            records_by_language[language] = completed
            continue

        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": question_prompt(question, choices)}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            for _, question, choices, _, _ in rows
        ]
        outputs = llm.generate(prompts=prompts, sampling_params=sampling)
        records = []
        for row, output in zip(rows, outputs):
            index, question, _, gold, subject = row
            completion = output.outputs[0]
            prediction, answer_text, missing_think_end = extract_choice(completion.text)
            records.append(
                {
                    "language": language,
                    "index": index,
                    "subject": subject,
                    "question_sha256_16": hashlib.sha256(question.encode()).hexdigest()[:16],
                    "gold": gold,
                    "prediction": prediction,
                    "correct": prediction == gold,
                    "scoring_rule_version": SCORING_RULE_VERSION,
                    "generated_tokens": len(completion.token_ids),
                    "finish_reason": completion.finish_reason,
                    "missing_think_end": missing_think_end,
                    "hit_max_tokens": len(completion.token_ids) >= args.max_tokens,
                    "answer_text": answer_text,
                    "response": completion.text,
                }
            )
        with output_path.open("w") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        records_by_language[language] = records
        summary = summarize(records_by_language)
        (args.output_dir / f"{summary_name}.partial.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
        )
        print(json.dumps({"language": language, **summary["per_language"][language]}))

    summary = summarize(records_by_language)
    summary["variant"] = args.variant
    summary["report_table15_qwen3_14b"] = 0.779
    (args.output_dir / f"{summary_name}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
