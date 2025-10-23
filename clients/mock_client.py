"""Deterministic mock client for offline development and tests."""
from __future__ import annotations

import re
from typing import Optional


_PROMPT_SENTENCE_PATTERN = re.compile(r'Sentence:\s+"(.+?)"')


def _extract_sentence(prompt: str) -> str:
    match = _PROMPT_SENTENCE_PATTERN.search(prompt)
    if match:
        return match.group(1)
    return prompt.strip()


class MockModelClient:
    """Simple mock implementation that performs lightweight text transforms."""

    def __init__(self, provider: str, *, offset: int = 0) -> None:
        self.provider = provider
        self.offset = offset

    def generate_text(self, prompt: str, model: str, temperature: float = 1.0, max_tokens: int = 2048) -> str:
        sentence = _extract_sentence(prompt)
        if "purposefully worse" in prompt:
            return f"{sentence.lower()} (mock-worse)"
        if "Rewrite the following sentence to be better" in prompt:
            return f"{sentence} (mock-better)"
        return sentence

    def rate_text(self, prompt: str, model: str, temperature: float = 0.0, max_tokens: int = 512) -> str:
        sentence = _extract_sentence(prompt)
        token_count = len(sentence.split())
        score = 50 + (token_count % 20) + self.offset
        score = max(1, min(100, score))
        return str(score)
