"""Hugging Face provider implementation (Inference API and optional local Transformers)."""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any

import httpx

from distillkit.core.config import ProviderConfig
from distillkit.core.exceptions import (
    ConfigurationError,
    ModelGenerationError,
    ModelUnavailableError,
    ProviderConnectionError,
)
from distillkit.core.models import ModelInfo
from distillkit.providers.base import BaseModelProvider, ProviderResult
from distillkit.utils.security import redact_secrets


class HuggingFaceProvider(BaseModelProvider):
    """Provider supporting Hugging Face Inference Endpoints and local Transformers models."""

    name = "huggingface"

    def __init__(self, config: ProviderConfig | None = None) -> None:
        self.config = config or ProviderConfig(name="huggingface")
        self.base_url = (
            self.config.base_url or "https://api-inference.huggingface.co/models"
        ).rstrip("/")
        self._local_pipelines: dict[str, Any] = {}

    def _api_key(self) -> str | None:
        return self.config.resolve_api_key() or os.environ.get("HF_TOKEN")

    def _is_local_path(self, model_name: str) -> bool:
        return Path(model_name).exists()

    async def check_connection(self) -> bool:
        if self.config.local_only:
            return True
        headers = {}
        token = self._api_key()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get("https://huggingface.co/api/whoami-v2", headers=headers)
                return resp.status_code in (200, 401)
        except httpx.HTTPError:
            return False

    async def list_models(self) -> list[ModelInfo]:
        models: list[ModelInfo] = []
        for local_name in self._local_pipelines:
            models.append(
                ModelInfo(
                    name=local_name,
                    identifier=local_name,
                    provider=self.name,
                    available=True,
                    details={"mode": "local_transformers"},
                )
            )
        return models

    async def load_model(self, model_name: str, *, confirm: bool = False) -> None:
        """Load a local Transformers model if path/local_only is used."""
        if not self._is_local_path(model_name) and not self.config.local_only:
            return
        if model_name in self._local_pipelines:
            return
        if not confirm:
            raise ConfigurationError(
                f"Loading local Hugging Face model {model_name!r} into memory requires explicit confirmation (confirm=True)."
            )
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ConfigurationError(
                "Local Hugging Face execution requires `pip install distillkit[huggingface]`."
            ) from exc

        def _load() -> Any:
            dtype: Any = "auto"
            if self.config.torch_dtype != "auto":
                dtype = getattr(torch, self.config.torch_dtype, "auto")
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=dtype,
                device_map=self.config.device,
            )
            return pipeline("text-generation", model=model, tokenizer=tokenizer)

        self._local_pipelines[model_name] = await asyncio.to_thread(_load)

    async def unload_model(self, model_name: str) -> None:
        self._local_pipelines.pop(model_name, None)

    async def generate(
        self,
        model_name: str,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> ProviderResult:
        if model_name in self._local_pipelines:
            return await self._generate_local(model_name, messages, temperature, max_tokens)

        if self._is_local_path(model_name) or self.config.local_only:
            raise ModelUnavailableError(
                f"Local model {model_name!r} is not loaded. Call load_model(..., confirm=True) first."
            )

        return await self._generate_remote(model_name, messages, temperature, max_tokens)

    async def _generate_local(
        self,
        model_name: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> ProviderResult:
        pipe = self._local_pipelines[model_name]
        prompt = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
        start = time.perf_counter()

        def _run() -> str:
            outputs = pipe(
                prompt,
                max_new_tokens=max_tokens,
                temperature=max(temperature, 1e-5),
                do_sample=temperature > 0,
                return_full_text=False,
            )
            return outputs[0]["generated_text"]

        text = await asyncio.to_thread(_run)
        return ProviderResult(
            content=text,
            model=model_name,
            provider=self.name,
            duration_seconds=time.perf_counter() - start,
        )

    async def _generate_remote(
        self,
        model_name: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> ProviderResult:
        token = self._api_key()
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        prompt = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
        url = f"{self.base_url}/{model_name}" if model_name not in self.base_url else self.base_url
        payload = {
            "inputs": prompt,
            "parameters": {
                "temperature": max(temperature, 1e-5),
                "max_new_tokens": max_tokens,
                "return_full_text": False,
            },
        }
        start = time.perf_counter()
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(self.config.timeout_seconds, connect=10.0)
            ) as client:
                resp = await client.post(url, headers=headers, json=payload)
                if resp.status_code in (401, 403):
                    raise ProviderConnectionError(
                        f"Hugging Face authentication failed (HTTP {resp.status_code})."
                    )
                if resp.status_code == 404:
                    raise ModelUnavailableError(f"Hugging Face model {model_name!r} not found.")
                resp.raise_for_status()
                data = resp.json()
        except (ProviderConnectionError, ModelUnavailableError):
            raise
        except httpx.HTTPError as exc:
            raise ModelGenerationError(
                f"Hugging Face request failed: {redact_secrets(str(exc), [token or ''])}"
            ) from exc

        if isinstance(data, list) and data:
            text = data[0].get("generated_text", "")
        elif isinstance(data, dict):
            text = data.get("generated_text", "") or data.get("choices", [{}])[0].get("message", {}).get("content", "")
        else:
            text = str(data)

        return ProviderResult(
            content=text,
            model=model_name,
            provider=self.name,
            duration_seconds=time.perf_counter() - start,
        )
