#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Rebuild the paper's exact 4,096-conversation ShareGPT input."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST = HERE / "data" / "sharegpt_manifest.json"
DEFAULT_OUTPUT = ROOT / "output" / "sharegpt_bench" / "data" / "sharegpt_vicuna_subset4096.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def array_rows(path: Path):
    """Stream top-level JSON records without loading the 673 MB source at once."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as handle:
        buffer = handle.read(1024 * 1024)
        position = buffer.index("[") + 1
        while True:
            while position < len(buffer) and buffer[position] in " \t\r\n,":
                position += 1
            if position < len(buffer) and buffer[position] == "]":
                return
            try:
                row, end = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    raise
                buffer = buffer[position:] + chunk
                position = 0
                continue
            yield row
            position = end
            if position > 1024 * 1024:
                buffer = buffer[position:]
                position = 0


def prepare(output: Path = DEFAULT_OUTPUT, source: Path | None = None) -> dict:
    manifest = json.loads(MANIFEST.read_text())
    if source is None:
        source = output.parent / "ShareGPT_V3_unfiltered_cleaned_split.json"
        if not source.exists():
            source.parent.mkdir(parents=True, exist_ok=True)
            temporary = source.with_suffix(".download")
            with urlopen(manifest["source_url"], timeout=60) as response, temporary.open("wb") as handle:
                shutil.copyfileobj(response, handle)
            temporary.replace(source)
    start, count = manifest["selection"]["start"], manifest["selection"]["count"]
    selected = []
    for index, row in enumerate(array_rows(source)):
        if index >= start:
            selected.append(row)
        if len(selected) == count:
            break
    payload = json.dumps(selected, ensure_ascii=False, indent=2).encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(payload)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Pinned full JSON; downloaded when omitted")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = prepare(args.output, args.source)
    print(f"Wrote {result['selection']['count']} conversations to {args.output}; SHA256 {result['subset_sha256']}")
