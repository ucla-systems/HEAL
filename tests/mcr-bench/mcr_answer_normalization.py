"""Strip registered EOS token IDs from generation suffixes.

Answer scoring uses the original generation token count and finish reason.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

NORMALIZATION_VERSION = "registered_terminal_eos_v1"
KNOWN_TERMINAL_TOKENS = (
    "</s>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|end_of_text|>",
    "<|eot_id|>",
    "<|eom_id|>",
)


def _token_id(value: Any) -> bool:
    return type(value) is int and value >= 0


def terminal_eos_ids(tokenizer: Any) -> frozenset[int]:
    """Collect declared EOS and recognized special-token end markers.

    IDs are registered special tokens with exact token/ID round trips.
    """
    special = frozenset(value for value in (getattr(tokenizer, "all_special_ids", None) or ()) if _token_id(value))
    eos = getattr(tokenizer, "eos_token_id", None)
    declared = {eos} if _token_id(eos) else {
        value for value in eos if _token_id(value)
    } if isinstance(eos, (list, tuple, set, frozenset)) else set()
    eos_spelling = getattr(tokenizer, "eos_token", None)
    unknown = getattr(tokenizer, "unk_token_id", None)

    def registered(value: Any, spelling: str | None = None) -> bool:
        if not _token_id(value) or value not in special:
            return False
        try:
            actual = tokenizer.convert_ids_to_tokens(value)
            if not isinstance(actual, str) or not actual or (spelling is not None and actual != spelling):
                return False
            reverse = tokenizer.convert_tokens_to_ids(actual)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return False
        if not _token_id(reverse) or reverse != value:
            return False
        # Some tokenizers deliberately share native EOS and UNK. Only an
        # explicit EOS declaration with the same spelling permits that case.
        if value == unknown and not (value in declared and isinstance(eos_spelling, str) and actual == eos_spelling):
            return False
        return True

    native_spelling = eos_spelling if _token_id(eos) and isinstance(eos_spelling, str) else None
    result = {value for value in declared if registered(value, native_spelling)}
    for spelling in KNOWN_TERMINAL_TOKENS:
        try:
            value = tokenizer.convert_tokens_to_ids(spelling)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            continue
        if registered(value, spelling):
            result.add(value)
    return frozenset(result)


def strip_terminal_eos(tokenizer: Any, token_ids: Sequence[int]) -> tuple[list[int], dict[str, Any]]:
    """Return trimmed token IDs and suffix-length metadata.

    Scoring uses the original generation length and finish reason.
    """
    original = list(token_ids)
    if not all(_token_id(value) for value in original):
        raise TypeError("token_ids must contain nonnegative integer token IDs")
    registered = terminal_eos_ids(tokenizer)
    end = len(original)
    while end and original[end - 1] in registered:
        end -= 1
    removed = original[end:]
    return original[:end], {
        "version": NORMALIZATION_VERSION,
        "removed_ids": removed,
        "registered_termination_ids": sorted(registered),
        "raw_token_count": len(original),
        "normalized_token_count": end,
        "removed_count": len(removed),
        "changed": bool(removed),
    }
