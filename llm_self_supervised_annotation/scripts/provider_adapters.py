"""Shared provider adapters for the AI-assisted annotation pipeline.

The pipeline should depend on agent roles and structured prediction contracts,
not on hardcoded provider details. This module centralizes:

- local ``.env`` loading,
- OpenAI Responses API calls,
- API key lookup,
- OpenRouter chat-completions calls, and
- Gemini generateContent calls.
"""

from __future__ import annotations

import base64
import json
import os
import re
import ssl
import time
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ProviderConfigError(RuntimeError):
    """Raised when provider configuration or credentials are missing."""


class ProviderAPIError(RuntimeError):
    """Raised when a provider returns an HTTP/API error."""

    def __init__(self, *, provider: str, model: str, status_code: int, body: str) -> None:
        self.provider = provider
        self.model = model
        self.status_code = status_code
        self.body = body
        super().__init__(f"{provider} {model} failed with HTTP {status_code}: {body[:500]}")


def load_dotenv(path: Path | None = None, *, override: bool = False) -> dict[str, str]:
    """Load simple KEY=VALUE pairs from a local .env file.

    Values already present in ``os.environ`` are preserved unless ``override``
    is true. Quotes around values are stripped. Comments and blank lines are
    ignored. This avoids adding a dependency just to read two API keys.
    """
    env_path = path or (PROJECT_ROOT / ".env")
    loaded: dict[str, str] = {}
    if not env_path.exists():
        return loaded

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", maxsplit=1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key:
            continue
        loaded[key] = value
        if override or key not in os.environ:
            os.environ[key] = value
    return loaded


def api_key_from_env(config: dict[str, Any]) -> str:
    if config.get("api_key"):
        return str(config["api_key"])
    env_names: list[str] = []
    if config.get("api_key_env"):
        env_names.append(str(config["api_key_env"]))
    if isinstance(config.get("api_key_envs"), list):
        env_names.extend(str(name) for name in config["api_key_envs"])
    for env_name in env_names:
        value = os.environ.get(env_name)
        if value:
            return value
    raise ProviderConfigError(f"Missing API key. Set one of: {', '.join(env_names)}")


def image_data_url(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{data}"


def image_inline_data(path: Path) -> dict[str, str]:
    return {
        "mimeType": "image/jpeg",
        "data": base64.b64encode(path.read_bytes()).decode("ascii"),
    }


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return str(content)


def extract_json_object(text: str) -> tuple[dict[str, Any] | None, bool]:
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed, True
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            return parsed[0], True
    except json.JSONDecodeError:
        pass

    array_match = re.search(r"\[\s*\{.*\}\s*\]", text, re.DOTALL)
    if array_match:
        try:
            parsed = json.loads(array_match.group(0))
            if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                return parsed[0], True
        except json.JSONDecodeError:
            pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None, False
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, False
    return (parsed, True) if isinstance(parsed, dict) else (None, False)


def _httpx_verify(config: dict[str, Any]) -> bool | str | ssl.SSLContext:
    if config.get("verify_ssl") is False:
        return False
    if config.get("ca_bundle_path"):
        return str(config["ca_bundle_path"])
    if config.get("ca_bundle_env"):
        env_value = os.environ.get(str(config["ca_bundle_env"]))
        if env_value:
            return env_value
    for env_name in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
        env_value = os.environ.get(env_name)
        if env_value:
            return env_value
    try:
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except Exception:
        pass
    try:
        import certifi

        return certifi.where()
    except Exception:
        return True


def _retry_delay(attempt: int) -> float:
    return min(8.0, 0.75 * (2 ** attempt))


def _is_retryable_status(status_code: int) -> bool:
    return status_code in {429, 500, 502, 503, 504}


class OpenRouterClient:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.base_url = str(config.get("base_url", "https://openrouter.ai/api/v1")).rstrip("/")
        self.api_key = api_key_from_env(config)
        self.timeout = float(config.get("timeout_sec", 180))
        self.extra_headers = dict(config.get("extra_headers", {}))
        self.verify = _httpx_verify(config)
        self.max_retries = int(config.get("max_retries", 2))

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        max_tokens: int = 1800,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        response: httpx.Response | None = None
        last_exc: httpx.RequestError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(timeout=self.timeout, verify=self.verify) as client:
                    response = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
                if response.status_code < 400 or not _is_retryable_status(response.status_code):
                    break
            except httpx.RequestError as exc:
                last_exc = exc
                response = None
            if attempt < self.max_retries:
                time.sleep(_retry_delay(attempt))
        if response is None:
            raise ProviderAPIError(
                provider="openrouter",
                model=model,
                status_code=0,
                body=str(last_exc) if last_exc else "request failed",
            ) from last_exc
        if response.status_code >= 400:
            raise ProviderAPIError(
                provider="openrouter",
                model=model,
                status_code=response.status_code,
                body=response.text,
            )
        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message", {})
        content = message.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]
            return "\n".join(parts)
        return str(content)

    def vision_chat(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        image_path: Path,
        temperature: float = 0.0,
        max_tokens: int = 1800,
    ) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_url(image_path)}},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]
        return self.chat(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )


class OpenAIResponsesClient:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.base_url = str(config.get("base_url", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key_from_env(config)
        self.timeout = float(config.get("timeout_sec", 180))
        self.verify = _httpx_verify(config)
        self.max_retries = int(config.get("max_retries", 2))
        self.default_reasoning_effort = config.get("reasoning_effort")
        self.default_text_verbosity = config.get("text_verbosity")

    def responses_create(
        self,
        *,
        model: str,
        input_items: list[dict[str, Any]] | str,
        instructions: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int = 1800,
        text_format: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        text_verbosity: str | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "input": input_items,
            "max_output_tokens": max_output_tokens,
        }
        if instructions:
            payload["instructions"] = instructions
        if temperature is not None:
            payload["temperature"] = temperature

        resolved_effort = reasoning_effort or self.default_reasoning_effort
        if resolved_effort:
            payload["reasoning"] = {"effort": str(resolved_effort)}

        resolved_verbosity = text_verbosity or self.default_text_verbosity
        if text_format is not None or resolved_verbosity:
            payload["text"] = {}
            if text_format is not None:
                payload["text"]["format"] = text_format
            if resolved_verbosity:
                payload["text"]["verbosity"] = str(resolved_verbosity)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        response: httpx.Response | None = None
        last_exc: httpx.RequestError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(timeout=self.timeout, verify=self.verify) as client:
                    response = client.post(f"{self.base_url}/responses", headers=headers, json=payload)
                if response.status_code < 400 or not _is_retryable_status(response.status_code):
                    break
            except httpx.RequestError as exc:
                last_exc = exc
                response = None
            if attempt < self.max_retries:
                time.sleep(_retry_delay(attempt))
        if response is None:
            raise ProviderAPIError(
                provider="openai",
                model=model,
                status_code=0,
                body=str(last_exc) if last_exc else "request failed",
            ) from last_exc
        if response.status_code >= 400:
            raise ProviderAPIError(
                provider="openai",
                model=model,
                status_code=response.status_code,
                body=response.text,
            )
        return self._extract_response_text(response.json())

    @staticmethod
    def _extract_response_text(data: dict[str, Any]) -> str:
        output_text = data.get("output_text")
        if isinstance(output_text, str) and output_text:
            return output_text

        parts: list[str] = []
        for item in data.get("output", []) or []:
            if not isinstance(item, dict):
                continue
            for content in item.get("content", []) or []:
                if not isinstance(content, dict):
                    continue
                if isinstance(content.get("text"), str):
                    parts.append(content["text"])
                elif isinstance(content.get("refusal"), str):
                    parts.append(content["refusal"])
        return "\n".join(parts)

    @staticmethod
    def _response_text_format(response_format: dict[str, Any] | None) -> dict[str, Any] | None:
        if not response_format:
            return None
        format_type = response_format.get("type")
        if format_type == "json_object":
            return {"type": "json_object"}
        if format_type == "json_schema":
            return response_format
        return None

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int = 1800,
        response_format: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        text_verbosity: str | None = None,
    ) -> str:
        instructions_parts: list[str] = []
        input_messages: list[dict[str, Any]] = []
        for message in messages:
            role = str(message.get("role", "user"))
            content = message.get("content", "")
            if role in {"system", "developer"}:
                instructions_parts.append(_content_to_text(content))
            else:
                input_messages.append({"role": role, "content": _content_to_text(content)})

        return self.responses_create(
            model=model,
            input_items=input_messages,
            instructions="\n\n".join(part for part in instructions_parts if part),
            temperature=temperature,
            max_output_tokens=max_tokens,
            text_format=self._response_text_format(response_format),
            reasoning_effort=reasoning_effort,
            text_verbosity=text_verbosity,
        )

    def vision_chat(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        image_path: Path,
        temperature: float | None = None,
        max_tokens: int = 1800,
        reasoning_effort: str | None = None,
    ) -> str:
        input_items = [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": user_prompt},
                    {"type": "input_image", "image_url": image_data_url(image_path)},
                ],
            }
        ]
        return self.responses_create(
            model=model,
            input_items=input_items,
            instructions=system_prompt,
            temperature=temperature,
            max_output_tokens=max_tokens,
            text_format={"type": "json_object"},
            reasoning_effort=reasoning_effort,
        )


class GeminiClient:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.base_url = str(config.get("base_url", "https://generativelanguage.googleapis.com/v1beta")).rstrip("/")
        self.api_key = api_key_from_env(config)
        self.timeout = float(config.get("timeout_sec", 180))
        self.verify = _httpx_verify(config)
        self.max_retries = int(config.get("max_retries", 2))

    def generate_content(
        self,
        *,
        model: str,
        parts: list[dict[str, Any]],
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 1800,
        response_mime_type: str | None = "application/json",
    ) -> str:
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
            },
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        if response_mime_type:
            payload["generationConfig"]["responseMimeType"] = response_mime_type

        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/models/{model}:generateContent"
        response: httpx.Response | None = None
        last_exc: httpx.RequestError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(timeout=self.timeout, verify=self.verify) as client:
                    response = client.post(url, headers=headers, json=payload)
                if response.status_code < 400 or not _is_retryable_status(response.status_code):
                    break
            except httpx.RequestError as exc:
                last_exc = exc
                response = None
            if attempt < self.max_retries:
                time.sleep(_retry_delay(attempt))
        if response is None:
            raise ProviderAPIError(
                provider="gemini",
                model=model,
                status_code=0,
                body=str(last_exc) if last_exc else "request failed",
            ) from last_exc
        if response.status_code >= 400:
            raise ProviderAPIError(
                provider="gemini",
                model=model,
                status_code=response.status_code,
                body=response.text,
            )
        data = response.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        content = candidates[0].get("content", {})
        parts_out = content.get("parts") or []
        return "\n".join(
            part.get("text", "")
            for part in parts_out
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )

    def vision_generate(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        image_path: Path,
        temperature: float = 0.0,
        max_output_tokens: int = 1800,
    ) -> str:
        parts = [
            {"inlineData": image_inline_data(image_path)},
            {"text": user_prompt},
        ]
        return self.generate_content(
            model=model,
            parts=parts,
            system_prompt=system_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            response_mime_type="application/json",
        )


def create_provider_client(
    provider_name: str,
    providers_config: dict[str, Any],
) -> OpenRouterClient | GeminiClient | OpenAIResponsesClient:
    config = providers_config[provider_name]
    provider = str(config.get("provider", provider_name)).lower()
    if provider == "openai":
        return OpenAIResponsesClient(config)
    if provider == "openrouter":
        return OpenRouterClient(config)
    if provider == "gemini":
        return GeminiClient(config)
    raise ProviderConfigError(f"Unsupported provider: {provider}")
