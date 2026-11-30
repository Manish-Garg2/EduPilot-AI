"""LLM provider abstraction for EduPilot AI.

Supports:
- Google Gemini via the official `google-genai` SDK
- OpenAI via the official `openai` SDK
- Clearly labelled Demo Mode fallback when no API key is configured
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from config.settings import AppConfig, SUPPORTED_MODELS


@dataclass
class LLMResult:
    """Structured response from an LLM provider."""

    text: str
    provider: str
    model: str
    is_demo_mode: bool = False
    error: Optional[str] = None


class LLMService:
    """Provider-agnostic interface for text generation."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def is_live_available(self, provider: Optional[str] = None) -> bool:
        target = (provider or self.config.llm_provider).lower()
        return self.config.is_provider_configured(target)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        demo_fallback_text: Optional[str] = None,
        force_demo_mode: bool = False,
    ) -> LLMResult:
        """Generate a response using the configured LLM provider or Demo Mode."""
        provider = self.config.llm_provider.lower()
        model = self.config.active_model
        temp = self.config.temperature if temperature is None else float(temperature)
        max_out = self.config.max_output_tokens if max_tokens is None else int(max_tokens)

        api_key = None if force_demo_mode else self.config.get_api_key(provider)
        if not api_key:
            fallback = demo_fallback_text or (
                "**[Demo Mode — No Live LLM API Key Configured]**\n\n"
                "An API key for the selected provider is not currently configured in "
                "environment variables. Configure `GEMINI_API_KEY` or `OPENAI_API_KEY` "
                "in your `.env` file to enable live LLM synthesis."
            )
            return LLMResult(
                text=fallback,
                provider=f"{provider} (Demo Mode)",
                model=model,
                is_demo_mode=True,
            )

        if provider not in SUPPORTED_MODELS:
            return LLMResult(
                text="Unsupported LLM provider selected. Please choose Gemini or OpenAI in Settings.",
                provider=provider,
                model=model,
                is_demo_mode=True,
                error=f"Unsupported provider: {provider}",
            )

        if model not in SUPPORTED_MODELS[provider]:
            return LLMResult(
                text=(
                    f"⚠️ **Configuration Notice**: Model `{model}` is not in the supported "
                    f"`{provider}` model list ({', '.join(SUPPORTED_MODELS[provider])})."
                ),
                provider=provider,
                model=model,
                is_demo_mode=False,
                error=f"Unsupported model: {model}",
            )

        try:
            if provider == "gemini":
                text = self._call_gemini(
                    api_key=api_key,
                    model=model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    history=history or [],
                    temperature=temp,
                    max_tokens=max_out,
                )
                return LLMResult(text=text, provider="gemini", model=model, is_demo_mode=False)

            if provider == "openai":
                text = self._call_openai(
                    api_key=api_key,
                    model=model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    history=history or [],
                    temperature=temp,
                    max_tokens=max_out,
                )
                return LLMResult(text=text, provider="openai", model=model, is_demo_mode=False)

        except Exception as exc:
            # Never leak API keys or silently fall back to Demo Mode on live provider errors
            safe_msg = self._sanitise_error(str(exc), api_key)
            return LLMResult(
                text=(
                    f"⚠️ **Live Provider Error (`{provider}` / `{model}`)**: "
                    f"The live API request failed and did not fall back to Demo Mode.\n\n"
                    f"**Error details:** `{safe_msg}`"
                ),
                provider=provider,
                model=model,
                is_demo_mode=False,
                error=safe_msg,
            )

    def test_connection(self) -> Tuple[bool, str]:
        """Perform a minimal live connection check if an API key is configured."""
        provider = self.config.llm_provider.lower()
        if not self.is_live_available(provider):
            return False, f"No API key configured for '{provider}' in environment or .env."
        result = self.generate(
            system_prompt="Respond with OK only.",
            user_prompt="Connection verification check.",
            temperature=0.0,
            max_tokens=16,
        )
        if result.error:
            return False, result.error
        return True, f"Live connection succeeded with {result.provider} ({result.model})."

    @staticmethod
    def _sanitise_error(message: str, api_key: str) -> str:
        cleaned = message.replace(api_key, "[REDACTED]") if api_key else message
        cleaned = re.sub(r"AIza[0-9A-Za-z_\-]{10,}", "[REDACTED_KEY]", cleaned)
        cleaned = re.sub(r"sk-[0-9A-Za-z_\-]{10,}", "[REDACTED_KEY]", cleaned)
        cleaned = re.sub(r"(?i)(api[_-]?key|key|token)=[^\s&\"']+", r"\1=[REDACTED]", cleaned)
        if len(cleaned) > 220:
            cleaned = cleaned[:217] + "..."
        return cleaned

    @staticmethod
    def _call_gemini(
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        history: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)

        contents: List[types.Content] = []
        for msg in history[-8:]:
            role = "user" if msg.get("role") == "user" else "model"
            text = (msg.get("content") or "").strip()
            if text:
                contents.append(
                    types.Content(role=role, parts=[types.Part.from_text(text=text)])
                )

        contents.append(
            types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])
        )

        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                max_output_tokens=max_tokens,
                http_options=types.HttpOptions(
                    timeout=25_000,
                    retry_options=types.HttpRetryOptions(
                        attempts=2,
                        initial_delay=0.5,
                        max_delay=2.0,
                    ),
                ),
            ),
        )
        return (response.text or "").strip()

    @staticmethod
    def _call_openai(
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        history: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for msg in history[-8:]:
            role = "user" if msg.get("role") == "user" else "assistant"
            content = (msg.get("content") or "").strip()
            if content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_prompt})

        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return (completion.choices[0].message.content or "").strip()
