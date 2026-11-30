"""Tests for Google Gemini & OpenAI provider integration, SDK calls, and secret redaction."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from config.settings import AppConfig, DEFAULT_GEMINI_MODEL, SUPPORTED_MODELS, get_config
from services.llm_service import LLMService


def _make_cfg(tmp_path) -> AppConfig:
    """Create an isolated AppConfig completely independent of .env and st.secrets."""
    return AppConfig(
        env_file=None,
        use_streamlit_secrets=False,
        data_dir=tmp_path / "data",
        uploads_dir=tmp_path / "data" / "uploads",
        chroma_dir=tmp_path / "data" / "chroma_db",
        sample_data_dir=tmp_path / "data" / "sample_data",
        db_path=tmp_path / "data" / "llm.db",
        evaluation_dir=tmp_path / "eval",
    )


def test_demo_mode_distinguished_from_live_mode(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    cfg = _make_cfg(tmp_path)
    cfg.llm_provider = "gemini"
    svc = LLMService(cfg)

    assert svc.is_live_available("gemini") is False
    res = svc.generate(system_prompt="Help.", user_prompt="Hello")
    assert res.is_demo_mode is True
    assert "Demo Mode" in res.provider


def test_env_file_model_configuration_respected(tmp_path, monkeypatch):
    monkeypatch.delenv("EDUPILOT_GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    custom_env = tmp_path / ".env"
    custom_env.write_text(
        "EDUPILOT_LLM_PROVIDER=gemini\n"
        "EDUPILOT_GEMINI_MODEL=gemini-3.5-flash-lite\n",
        encoding="utf-8",
    )

    cfg = AppConfig(
        env_file=custom_env,
        data_dir=tmp_path / "data",
        uploads_dir=tmp_path / "data" / "uploads",
        chroma_dir=tmp_path / "data" / "chroma_db",
        sample_data_dir=tmp_path / "data" / "sample_data",
        db_path=tmp_path / "data" / "env_respect.db",
        evaluation_dir=tmp_path / "eval",
    )
    assert cfg.gemini_model == "gemini-3.5-flash-lite"
    assert cfg.active_model == "gemini-3.5-flash-lite"


def test_gemini_sdk_invocation_with_mocked_client(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaMockTestKey1234567890")

    cfg = _make_cfg(tmp_path)
    cfg.llm_provider = "gemini"
    cfg.gemini_model = DEFAULT_GEMINI_MODEL
    assert cfg.gemini_model in SUPPORTED_MODELS["gemini"]

    captured = {}

    class FakeModels:
        def generate_content(self, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return SimpleNamespace(text="Grounded answer [sample_academic_policy.pdf, p. 2].")

    class FakeClient:
        def __init__(self, api_key):
            captured["api_key"] = api_key
            self.models = FakeModels()

    import google.genai as real_genai

    monkeypatch.setattr(real_genai, "Client", FakeClient)

    svc = LLMService(cfg)
    assert svc.is_live_available("gemini") is True

    result = svc.generate(
        system_prompt="Cite evidence strictly.",
        user_prompt="What is the late penalty?",
        history=[
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ],
        temperature=0.15,
        max_tokens=512,
    )

    assert result.is_demo_mode is False
    assert result.error is None
    assert result.provider == "gemini"
    assert result.model == DEFAULT_GEMINI_MODEL
    assert "Grounded answer" in result.text
    assert captured["api_key"] == "AIzaMockTestKey1234567890"
    assert captured["model"] == DEFAULT_GEMINI_MODEL
    assert len(captured["contents"]) == 3
    assert [c.role for c in captured["contents"]] == ["user", "model", "user"]
    assert captured["config"].system_instruction == "Cite evidence strictly."
    assert captured["config"].temperature == 0.15
    assert captured["config"].max_output_tokens == 512


def test_gemini_error_redacts_secrets_and_no_silent_demo_fallback(tmp_path, monkeypatch):
    secret = "AIzaVerySecretLeakCandidate99999"
    monkeypatch.setenv("GEMINI_API_KEY", secret)

    cfg = _make_cfg(tmp_path)
    cfg.llm_provider = "gemini"

    class FailingClient:
        def __init__(self, api_key):
            raise RuntimeError(
                f"403 Forbidden for https://generativelanguage.googleapis.com?key={secret}"
            )

    import google.genai as real_genai

    monkeypatch.setattr(real_genai, "Client", FailingClient)

    svc = LLMService(cfg)
    result = svc.generate(
        system_prompt="System",
        user_prompt="Question",
        demo_fallback_text="Extractive preview fallback.",
    )

    assert result.is_demo_mode is False
    assert result.error is not None
    assert secret not in result.text
    assert secret not in result.error
    assert "[REDACTED" in result.error
    assert "Live Provider Error" in result.text
    assert "did not fall back to Demo Mode" in result.text
    assert "Extractive preview fallback." not in result.text


def test_invalid_model_name_rejected_cleanly(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeValidFormatKey12345")
    cfg = _make_cfg(tmp_path)
    cfg.llm_provider = "gemini"
    cfg.gemini_model = "gemini-2.5-flash"

    svc = LLMService(cfg)
    res = svc.generate("sys", "usr")
    assert res.error is not None
    assert "Unsupported model" in res.error


@pytest.mark.skipif(
    not get_config().is_provider_configured("gemini"),
    reason="No live GEMINI_API_KEY/GOOGLE_API_KEY configured in environment or .env.",
)
def test_live_gemini_smoke_if_key_present():
    cfg = get_config()
    cfg.llm_provider = "gemini"
    svc = LLMService(cfg)
    ok, msg = svc.test_connection()
    assert ok is True, msg
