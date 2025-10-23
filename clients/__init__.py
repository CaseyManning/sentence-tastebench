"""Convenience helpers for instantiating model clients."""
from __future__ import annotations

import os
from typing import Dict, Optional

from .anthropic_client import AnthropicClient, AnthropicConfig
from .base import ModelClient
from .openai_client import OpenAIClient, OpenAIConfig


class UnsupportedProviderError(ValueError):
    """Raised when attempting to instantiate a provider without a client."""


def _env_or_default(explicit: Optional[str], env_key: str) -> Optional[str]:
    if explicit is not None:
        return explicit
    return os.getenv(env_key)


def create_client(provider: str, *, api_key: Optional[str] = None, base_url: Optional[str] = None) -> ModelClient:
    """Instantiate a concrete ``ModelClient`` for ``provider``.

    Environment variables are used as fallbacks when explicit arguments are not
    supplied:

    ``OPENAI_API_KEY`` / ``OPENAI_BASE_URL`` for the OpenAI provider and
    ``ANTHROPIC_API_KEY`` / ``ANTHROPIC_BASE_URL`` for the Anthropic provider.
    """

    provider_key = provider.lower()
    if provider_key == "openai":
        config = OpenAIConfig(
            api_key=_env_or_default(api_key, "OPENAI_API_KEY"),
            base_url=_env_or_default(base_url, "OPENAI_BASE_URL"),
        )
        return OpenAIClient(config)
    if provider_key == "anthropic":
        config = AnthropicConfig(
            api_key=_env_or_default(api_key, "ANTHROPIC_API_KEY"),
            base_url=_env_or_default(base_url, "ANTHROPIC_BASE_URL"),
        )
        return AnthropicClient(config)
    raise UnsupportedProviderError(f"Unsupported provider: {provider}")


def list_supported_providers() -> Dict[str, str]:
    """Return a mapping of provider identifiers to human-readable names."""

    return {
        "openai": "OpenAI",
        "anthropic": "Anthropic",
    }
