"""Model registry for discovering providers and models."""

from __future__ import annotations

from distillkit.core.config import AppSettings, ProviderConfig
from distillkit.core.exceptions import ConfigurationError
from distillkit.core.models import ModelInfo
from distillkit.providers.anthropic import AnthropicProvider
from distillkit.providers.base import BaseModelProvider
from distillkit.providers.custom_http import CustomHTTPProvider
from distillkit.providers.gemini import GeminiProvider
from distillkit.providers.huggingface import HuggingFaceProvider
from distillkit.providers.ollama import OllamaProvider
from distillkit.providers.openai_compat import OpenAICompatibleProvider


class ModelRegistry:
    """Central registry for instantiating providers and discovering available models."""

    SUPPORTED_PROVIDERS = (
        "ollama",
        "huggingface",
        "openai_compatible",
        "gemini",
        "anthropic",
        "custom_http",
    )

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or AppSettings()

    def get_provider(
        self,
        provider_name: str,
        config: ProviderConfig | None = None,
        *,
        allow_private_network: bool = False,
    ) -> BaseModelProvider:
        name = provider_name.lower().strip()
        cfg = config or ProviderConfig(name=name)
        if name == "ollama":
            if not cfg.base_url:
                cfg = cfg.model_copy(update={"base_url": self.settings.ollama_base_url})
            return OllamaProvider(cfg)
        if name == "openai_compatible":
            return OpenAICompatibleProvider(cfg)
        if name == "gemini":
            return GeminiProvider(cfg)
        if name == "anthropic":
            return AnthropicProvider(cfg)
        if name == "huggingface":
            return HuggingFaceProvider(cfg)
        if name == "custom_http":
            return CustomHTTPProvider(cfg, allow_private_network=allow_private_network)
        raise ConfigurationError(
            f"Unsupported provider {provider_name!r}. Supported: {', '.join(self.SUPPORTED_PROVIDERS)}"
        )

    async def list_providers_status(self) -> list[dict[str, object]]:
        """Return availability status for built-in providers."""
        results: list[dict[str, object]] = []
        for name in self.SUPPORTED_PROVIDERS:
            if name == "custom_http":
                results.append(
                    {"provider": name, "connected": False, "note": "Requires endpoint configuration"}
                )
                continue
            provider = self.get_provider(name)
            connected = await provider.check_connection()
            results.append({"provider": name, "connected": connected})
        return results

    async def discover_models(self, provider_name: str = "ollama") -> list[ModelInfo]:
        """Discover models from a given provider."""
        provider = self.get_provider(provider_name)
        return await provider.list_models()
