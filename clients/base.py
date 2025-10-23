"""Common interfaces shared by model-specific clients."""
from __future__ import annotations

from typing import Protocol


class ModelClient(Protocol):
    """Protocol implemented by model backend clients."""

    def generate_text(self, prompt: str, model: str, temperature: float = 1.0, max_tokens: int = 2048) -> str:
        ...

    def rate_text(self, prompt: str, model: str, temperature: float = 0.0, max_tokens: int = 512) -> str:
        ...
