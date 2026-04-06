
import json
import os
import pytest
from unittest.mock import patch, MagicMock

from zettelkasten_assistant.services.llm import LLMClient


# ---------------------------------------------------------------------------
# Stub provider tests
# ---------------------------------------------------------------------------

def test_stub_summarize():
    llm = LLMClient("stub")
    result = llm.summarize("First sentence. Second sentence. Third sentence. Fourth.")
    assert "First sentence" in result
    assert result.count(".") <= 3


def test_stub_generate_summary_within_limit():
    llm = LLMClient("stub")
    long_text = "word " * 200
    result = llm.generate_summary(long_text, max_length=50)
    assert len(result) <= 50


def test_stub_feynman_probe_complete():
    llm = LLMClient("stub")
    long_explanation = " ".join(["word"] * 50)
    assert llm.feynman_probe("concept", long_explanation) == "FEYNMAN_COMPLETE"


def test_stub_feynman_probe_question():
    llm = LLMClient("stub")
    short_explanation = "short"
    result = llm.feynman_probe("concept", short_explanation)
    assert result != "FEYNMAN_COMPLETE"


def test_stub_suggest_metadata():
    llm = LLMClient("stub")
    result = llm.suggest_metadata("Machine learning is a branch of artificial intelligence")
    assert "title" in result
    assert "tags" in result
    assert isinstance(result["tags"], list)


def test_stub_refine():
    llm = LLMClient("stub")
    draft = "Some draft text here"
    assert llm.refine(draft) == draft


# ---------------------------------------------------------------------------
# _strip_json_fences tests
# ---------------------------------------------------------------------------

def test_strip_json_fences_with_fences():
    raw = '```json\n{"title": "Test", "tags": ["a"], "summary": "s"}\n```'
    result = LLMClient._strip_json_fences(raw)
    data = json.loads(result)
    assert data["title"] == "Test"


def test_strip_json_fences_no_fences():
    raw = '{"title": "Test", "tags": ["a"], "summary": "s"}'
    result = LLMClient._strip_json_fences(raw)
    data = json.loads(result)
    assert data["title"] == "Test"


def test_strip_json_fences_bare_fences():
    raw = '```\n{"title": "T"}\n```'
    result = LLMClient._strip_json_fences(raw)
    data = json.loads(result)
    assert data["title"] == "T"


def test_suggest_metadata_wrapped_json(monkeypatch):
    """Verify suggest_metadata handles markdown-fenced JSON responses."""
    llm = LLMClient("stub")
    llm.provider = "openai"
    llm._openai = MagicMock()
    mock_resp = MagicMock()
    mock_resp.choices = [MagicMock()]
    mock_resp.choices[0].message.content = '```json\n{"title": "AI Note", "tags": ["ai"], "summary": "About AI"}\n```'
    llm._openai.chat.completions.create.return_value = mock_resp

    result = llm.suggest_metadata("Some text about artificial intelligence")
    assert result["title"] == "AI Note"
    assert result["tags"] == ["ai"]


# ---------------------------------------------------------------------------
# Provider fallback tests (no API key → stub)
# ---------------------------------------------------------------------------

def test_moonshot_no_key_falls_to_stub(monkeypatch):
    monkeypatch.delenv("MOONSHOT_API_KEY", raising=False)
    llm = LLMClient("moonshot")
    assert llm.provider == "stub"


def test_ollama_no_key_still_works(monkeypatch):
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    with patch.dict(os.environ, {}, clear=False):
        llm = LLMClient("ollama")
    # ollama doesn't need a key, but OpenAI init may fail without server
    # Provider stays as "ollama" if openai module exists
    assert llm.provider in ("ollama", "stub")


def test_anthropic_no_key_falls_to_stub(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    llm = LLMClient("anthropic")
    assert llm.provider == "stub"


def test_openai_no_key_falls_to_stub(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    llm = LLMClient("openai")
    assert llm.provider == "stub"


# ---------------------------------------------------------------------------
# General LLMClient tests
# ---------------------------------------------------------------------------

def test_provider_case_insensitive():
    llm = LLMClient("OpenAI")
    # Falls to stub (no key), but originally parsed as lowercase
    assert llm.provider in ("openai", "stub")


def test_model_default_per_provider():
    for provider, expected_model in [
        ("openai", "gpt-4o-mini"),
        ("anthropic", "claude-sonnet-4-5-20250929"),
        ("zai", "glm-5.1"),
        ("moonshot", "moonshot-v1-8k"),
    ]:
        # Clear ZK_LLM_MODEL so provider defaults kick in
        with patch.dict(os.environ, {"ZK_LLM_MODEL": ""}, clear=False):
            llm = LLMClient(provider)
        assert llm.model == expected_model, f"{provider}: expected {expected_model}, got {llm.model}"
