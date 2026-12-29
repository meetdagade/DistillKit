"""Model provider adapters and registry."""

from distillkit.providers.anthropic import AnthropicProvider
from distillkit.providers.base import BaseModelProvider, ProviderResult
from distillkit.providers.custom_http import CustomHTTPProvider
from distillkit.providers.gemini import GeminiProvider
from distillkit.providers.huggingface import HuggingFaceProvider
from distillkit.providers.ollama import OllamaProvider
from distillkit.providers.openai_compat import OpenAICompatibleProvider
from distillkit.providers.registry import ModelRegistry

__all__ = [
    "AnthropicProvider",
    "BaseModelProvider",
    "CustomHTTPProvider",
    "GeminiProvider",
    "HuggingFaceProvider",
    "ModelRegistry",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "ProviderResult",
]
