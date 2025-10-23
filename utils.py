"""Shared utilities for the sentence benchmarking pipeline."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List


_SENTENCE_BOUNDARY_PATTERN = re.compile(r"(?<=[.!?])\s+")


def ensure_parent_dir(path: Path) -> None:
    """Create the parent directory for ``path`` if it does not yet exist."""

    path.parent.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, data: Any) -> None:
    """Persist ``data`` as JSON at ``path`` with UTF-8 encoding."""

    ensure_parent_dir(path)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def load_json(path: Path) -> Any:
    """Load JSON content from ``path`` and return it as Python data structures."""

    return json.loads(path.read_text(encoding="utf-8"))


def utc_now_timestamp() -> str:
    """Return a compact UTC timestamp suitable for filenames."""

    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def normalise_sentence(sentence: str) -> str:
    """Collapse whitespace inside ``sentence`` and strip leading/trailing spaces."""

    return " ".join(sentence.strip().split())


def extract_sentences(text: str, min_words: int = 6) -> List[str]:
    """Split ``text`` into sentences and filter by length measured in words.

    Parameters
    ----------
    text:
        Raw text to split into sentences.
    min_words:
        Minimum number of whitespace-delimited tokens a sentence must contain.

    Returns
    -------
    list of str
        Sentences that satisfy the length requirement, with normalised whitespace.
    """

    if min_words < 1:
        raise ValueError("min_words must be at least 1")

    candidate_sentences = _SENTENCE_BOUNDARY_PATTERN.split(text.replace("\n", " "))
    filtered: List[str] = []
    for candidate in candidate_sentences:
        sentence = normalise_sentence(candidate)
        if not sentence:
            continue
        if len(sentence.split()) >= min_words:
            filtered.append(sentence)
    return filtered


def read_corpus(path: Path, min_words: int = 6, limit: int | None = None) -> List[str]:
    """Read ``path`` and extract sentences filtered by ``min_words``.

    The optional ``limit`` parameter can be used to cap the number of returned
    sentences, which is useful for dry-run scenarios or unit tests.
    """

    sentences = extract_sentences(path.read_text(encoding="utf-8"), min_words=min_words)
    if limit is not None:
        return sentences[:limit]
    return sentences


def find_latest_file(directory: Path, pattern: str = "*.json") -> Path | None:
    """Return the most recently named file matching ``pattern`` in ``directory``."""

    if not directory.exists():
        return None
    candidates = sorted(directory.glob(pattern))
    if not candidates:
        return None
    return candidates[-1]


def flatten_dict(nested: Dict[str, Dict[str, Any]], *, delimiter: str = "/") -> Dict[str, Any]:
    """Flatten a nested ``dict`` keyed by provider -> model into ``provider/model`` keys."""

    flattened: Dict[str, Any] = {}
    for provider, models in nested.items():
        for model, value in models.items():
            flattened[f"{provider}{delimiter}{model}"] = value
    return flattened


def unflatten_dict(flattened: Dict[str, Any], *, delimiter: str = "/") -> Dict[str, Dict[str, Any]]:
    """Reconstruct a provider -> model mapping from flattened keys."""

    nested: Dict[str, Dict[str, Any]] = {}
    for key, value in flattened.items():
        try:
            provider, model = key.split(delimiter, 1)
        except ValueError as exc:  # pragma: no cover - defensive guard
            raise ValueError(f"Invalid flattened key '{key}'") from exc
        nested.setdefault(provider, {})[model] = value
    return nested


def safe_int(text: str) -> int | None:
    """Extract the first integer value from ``text`` if present."""

    match = re.search(r"(-?\d+)", text)
    if not match:
        return None
    return int(match.group(1))
