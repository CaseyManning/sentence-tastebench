"""Utilities shared across the benchmark pipeline steps."""
from __future__ import annotations

import threading
from typing import Dict, Iterable, List, Mapping, MutableMapping

from clients import UnsupportedProviderError, create_client
from clients.mock_client import MockModelClient


def make_model_key(provider: str, model_name: str) -> str:
    return f"{provider}/{model_name}"


def split_model_key(model_key: str) -> tuple[str, str]:
    provider, model_name = model_key.split("/", 1)
    return provider, model_name


def select_model_config(all_config: Mapping[str, List[str]], providers: Iterable[str] | None) -> Dict[str, List[str]]:
    if not providers:
        return {provider: list(models) for provider, models in all_config.items()}
    selected: Dict[str, List[str]] = {}
    for provider in providers:
        provider_key = provider.lower()
        if provider_key not in all_config:
            raise UnsupportedProviderError(
                f"Unknown provider '{provider}'. Available: {', '.join(sorted(all_config))}"
            )
        selected[provider_key] = list(all_config[provider_key])
    return selected


def instantiate_clients(model_config: Mapping[str, List[str]], use_mock: bool):
    clients: MutableMapping[str, object] = {}
    for provider in model_config:
        if use_mock:
            clients[provider] = MockModelClient(provider)
        else:
            clients[provider] = create_client(provider)
    return clients


class ThreadLocalClientPool:
    """Provide a thread-local cache of instantiated clients for concurrency."""

    def __init__(self, model_config: Mapping[str, List[str]], use_mock: bool):
        self._model_config = {provider: list(models) for provider, models in model_config.items()}
        self._use_mock = use_mock
        self._local = threading.local()

    def clients(self):
        cached = getattr(self._local, "clients", None)
        if cached is None:
            cached = instantiate_clients(self._model_config, self._use_mock)
            self._local.clients = cached
        return cached

    def get(self, provider: str):
        return self.clients()[provider]
