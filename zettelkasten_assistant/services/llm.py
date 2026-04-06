
from __future__ import annotations
import json
import os
import time
from pathlib import Path
from typing import Optional, List

# Default models per provider
_DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-sonnet-4-5-20250929",
    "zai": "glm-5.1",
    "kimi": "kimi-for-coding",
    "moonshot": "moonshot-v1-8k",
    "ollama": "",  # must be set via ZK_LLM_MODEL (e.g. llama3, mistral)
}

# Kimi-code OAuth configuration
_KIMI_CODE_BASE_URL = "https://api.kimi.com/coding/v1"
_KIMI_TOKEN_PATH = Path.home() / ".kimi" / "credentials" / "kimi-code.json"
_KIMI_REFRESH_URL = "https://auth.kimi.com/api/oauth/token"
_KIMI_CLIENT_ID = "17e5f671-d194-4dfb-9706-5516cb48c098"

# OpenAI-compatible base URLs (non-kimi providers)
_COMPAT_BASE_URLS = {
    "zai": "https://api.z.ai/api/paas/v4/",
    "moonshot": "https://api.moonshot.cn/v1",
    "ollama": "http://localhost:11434/v1",
}

# Env var names per provider for API keys
_PROVIDER_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "zai": "ZAI_API_KEY",
    "moonshot": "MOONSHOT_API_KEY",
}


class LLMClient:
    """A thin wrapper for pluggable LLM providers.
    Supports: 'openai', 'anthropic', 'zai', 'kimi' (OAuth or API key), 'moonshot', 'ollama', and 'stub' (canned responses).
    """

    def __init__(self, provider: str = "stub", api_key: str = "", api_base: str = ""):
        self.provider = provider.lower()
        self.api_key = api_key
        self.api_base = api_base
        self._openai = None
        self._anthropic = None
        self.model = os.getenv("ZK_LLM_MODEL", "") or _DEFAULT_MODELS.get(self.provider, "")

        if self.provider == "kimi":
            self._init_kimi_code()
        elif self.provider in ("openai", "zai", "moonshot", "ollama"):
            self._init_openai_compatible()
        elif self.provider == "anthropic":
            self._init_anthropic()
        # else: stub — no client needed

    def _resolve_api_key(self) -> str:
        """Resolve API key from constructor arg or env var."""
        if self.api_key:
            return self.api_key
        env_var = _PROVIDER_KEY_ENV.get(self.provider, "")
        return os.getenv(env_var, "") if env_var else ""

    def _init_openai_compatible(self):
        """Initialize OpenAI-compatible client (works for openai, zai, moonshot, ollama)."""
        key = self._resolve_api_key()
        # ollama runs locally and doesn't require an API key
        if not key and self.provider != "ollama":
            print(f"[LLM] No API key for {self.provider}, falling back to stub")
            self.provider = "stub"
            return
        try:
            if self.provider == "zai":
                from zhipuai import ZhipuAI
                self._openai = ZhipuAI(api_key=key)
            else:
                from openai import OpenAI
                if self.provider == "ollama":
                    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
                else:
                    base_url = _COMPAT_BASE_URLS.get(self.provider) or (self.api_base or None)
                self._openai = OpenAI(api_key=key or "ollama", base_url=base_url)
        except Exception as e:
            print(f"[LLM] Client init failed for {self.provider}, falling back to stub: {e}")
            self.provider = "stub"

    def _init_anthropic(self):
        """Initialize Anthropic Claude client."""
        key = self._resolve_api_key()
        if not key:
            print("[LLM] No ANTHROPIC_API_KEY set, falling back to stub")
            self.provider = "stub"
            return
        try:
            from anthropic import Anthropic
            self._anthropic = Anthropic(api_key=key)
        except Exception as e:
            print(f"[LLM] Anthropic import failed, falling back to stub: {e}")
            self.provider = "stub"

    # ------------------------------------------------------------------
    # Kimi-code OAuth support
    # ------------------------------------------------------------------

    def _init_kimi_code(self):
        """Initialize kimi-code client.

        Supports two authentication modes:
        1. API key (KIMI_API_KEY env var) — for Kimi Code membership.
        2. OAuth tokens from kimi-cli (fallback) — reads ~/.kimi/credentials/kimi-code.json.
        """
        # Mode 1: API key authentication (membership)
        api_key = os.getenv("KIMI_API_KEY", "")
        if api_key:
            try:
                from openai import OpenAI
                import platform as _platform
                import socket
                device_id = ""
                di_path = Path.home() / ".kimi" / "device_id"
                if di_path.exists():
                    device_id = di_path.read_text(encoding="utf-8").strip()
                self._openai = OpenAI(
                    api_key=api_key,
                    base_url=_KIMI_CODE_BASE_URL,
                    default_headers={
                        "X-Msh-Platform": "kimi_cli",
                        "X-Msh-Device-Name": _platform.node() or socket.gethostname(),
                        "X-Msh-Device-Id": device_id,
                    },
                )
                print("[LLM] Kimi Code initialized with API key")
                return
            except Exception as e:
                print(f"[LLM] Kimi API key init failed, trying OAuth: {e}")

        # Mode 2: OAuth token authentication (kimi-cli)
        token = self._load_kimi_token()
        if not token:
            print("[LLM] No kimi credentials found. Set KIMI_API_KEY or run 'kimi login'. Falling back to stub")
            self.provider = "stub"
            return
        access_token = token.get("access_token", "")
        refresh_tok = token.get("refresh_token", "")
        expires_at = token.get("expires_at", 0)

        # Refresh if expired or within 5 minutes of expiry
        if not access_token or time.time() >= expires_at - 300:
            if refresh_tok:
                try:
                    access_token = self._refresh_kimi_token(refresh_tok)
                except Exception as e:
                    print(f"[LLM] Kimi token refresh failed, falling back to stub: {e}")
                    self.provider = "stub"
                    return
            else:
                print("[LLM] Kimi token expired and no refresh token available, falling back to stub")
                self.provider = "stub"
                return

        try:
            from openai import OpenAI
            import platform as _platform
            import socket
            device_id = ""
            di_path = Path.home() / ".kimi" / "device_id"
            if di_path.exists():
                device_id = di_path.read_text(encoding="utf-8").strip()
            self._openai = OpenAI(
                api_key=access_token,
                base_url=_KIMI_CODE_BASE_URL,
                default_headers={
                    "X-Msh-Platform": "kimi_cli",
                    "X-Msh-Device-Name": _platform.node() or socket.gethostname(),
                    "X-Msh-Device-Id": device_id,
                },
            )
        except Exception as e:
            print(f"[LLM] Kimi client init failed, falling back to stub: {e}")
            self.provider = "stub"

    @staticmethod
    def _load_kimi_token() -> dict:
        """Load kimi-code OAuth token from disk. Returns empty dict if not found."""
        try:
            if _KIMI_TOKEN_PATH.exists():
                return json.loads(_KIMI_TOKEN_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
        return {}

    @staticmethod
    def _refresh_kimi_token(refresh_token: str) -> str:
        """Refresh kimi-code OAuth token. Returns new access token and saves to disk."""
        import httpx

        resp = httpx.post(
            _KIMI_REFRESH_URL,
            data={
                "client_id": _KIMI_CLIENT_ID,
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
            },
            timeout=15,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Token refresh failed ({resp.status_code}): {resp.text[:200]}")

        data = resp.json()
        new_access_token = data["access_token"]

        # Persist refreshed token back to file
        try:
            token_data = {
                "access_token": new_access_token,
                "refresh_token": data["refresh_token"],
                "expires_at": time.time() + float(data.get("expires_in", 3600)),
                "scope": data.get("scope", "kimi-code"),
                "token_type": data.get("token_type", "Bearer"),
            }
            _KIMI_TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
            _KIMI_TOKEN_PATH.write_text(json.dumps(token_data, ensure_ascii=False), encoding="utf-8")
        except Exception as e:
            print(f"[LLM] Warning: could not persist refreshed kimi token: {e}")

        return new_access_token

    def _chat(self, system: str, user: str, temperature: float = 0.3,
              max_tokens: int = 300, assistant_prefill: str = "") -> str:
        """Unified chat call across all providers.

        Args:
            system: System prompt.
            user: User message content.
            temperature: Sampling temperature.
            max_tokens: Max tokens in response.
            assistant_prefill: Optional assistant prefill (used by feynman_probe).

        Returns:
            The text response from the LLM.
        """
        if self.provider == "anthropic" and self._anthropic:
            return self._chat_anthropic(system, user, temperature, max_tokens, assistant_prefill)
        if self.provider in ("openai", "zai", "kimi", "moonshot", "ollama") and self._openai:
            return self._chat_openai(system, user, temperature, max_tokens, assistant_prefill)
        return ""  # stub

    def _chat_openai(self, system: str, user: str, temperature: float,
                     max_tokens: int, assistant_prefill: str) -> str:
        """OpenAI-compatible chat (openai, zai, kimi)."""
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if assistant_prefill:
            msgs.append({"role": "assistant", "content": assistant_prefill})
        resp = self._openai.chat.completions.create(
            model=self.model, messages=msgs, temperature=temperature, max_tokens=max_tokens
        )
        return resp.choices[0].message.content.strip()

    def _chat_anthropic(self, system: str, user: str, temperature: float,
                        max_tokens: int, assistant_prefill: str) -> str:
        """Anthropic Claude chat."""
        msgs = [{"role": "user", "content": user}]
        if assistant_prefill:
            msgs.append({"role": "assistant", "content": assistant_prefill})
        resp = self._anthropic.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            messages=msgs,
        )
        return resp.content[0].text.strip()

    @staticmethod
    def _strip_json_fences(text: str) -> str:
        """Remove markdown code fences wrapping JSON (common with local models)."""
        text = text.strip()
        if text.startswith("```"):
            first_nl = text.index("\n") if "\n" in text else len(text)
            text = text[first_nl + 1:]
            if text.endswith("```"):
                text = text[:-3].strip()
        return text

    # ------------------------------------------------------------------
    # Public API — same signatures as before
    # ------------------------------------------------------------------

    def summarize(self, text: str, sentences: int = 3) -> str:
        if self.provider == "stub":
            parts = [p.strip() for p in text.split('.') if p.strip()]
            return '. '.join(parts[:sentences]) + ('.' if parts else '')
        try:
            return self._chat(
                system="Summarize text concisely.",
                user=f"Summarize in {sentences} sentences:\n{text}",
                temperature=0.2,
                max_tokens=300,
            )
        except Exception as e:
            print(f"[LLM] summarize error: {e}")
            return ""

    def generate_summary(self, text: str, max_length: int = 280) -> str:
        """Generate a concise summary within the specified character limit."""
        if self.provider == "stub":
            words = text.strip().split()
            summary = ""
            for word in words:
                if len(summary + " " + word) > max_length:
                    break
                summary += " " + word if summary else word
            return summary.strip()

        try:
            summary = self._chat(
                system=f"Create a concise summary that captures the key points. Keep it under {max_length} characters.",
                user=f"Summarize this text concisely:\n{text}",
                temperature=0.2,
                max_tokens=max_length // 4,
            )
            if len(summary) > max_length:
                summary = summary[:max_length - 3] + "..."
            return summary
        except Exception as e:
            print(f"[LLM] generate_summary error: {e}")
            return text[:max_length - 3] + "..." if len(text) > max_length else text

    def feynman_probe(self, concept: str, explanation: str) -> str:
        """Return either a single-question probe, or 'FEYNMAN_COMPLETE'."""
        if self.provider == "stub":
            return "FEYNMAN_COMPLETE" if len(explanation.split()) > 40 else "Can you define the key term more simply?"
        try:
            return self._chat(
                system="You are Kyno, a curious 12-year-old. Ask one simple question to clarify.",
                user=f"The user is explaining: {concept}\nTheir explanation: {explanation}",
                temperature=0.7,
                max_tokens=120,
                assistant_prefill="If the explanation is perfectly clear to a 12-year-old, reply exactly 'FEYNMAN_COMPLETE'. Otherwise ask one short question.",
            )
        except Exception as e:
            print(f"[LLM] probe error: {e}")
            return "Can you give a concrete example?"

    def refine(self, draft: str) -> str:
        if self.provider == "stub":
            return draft
        try:
            return self._chat(
                system="Rewrite clearly and concisely, suitable for a permanent Zettelkasten note.",
                user=draft,
                temperature=0.3,
                max_tokens=400,
            )
        except Exception as e:
            print(f"[LLM] refine error: {e}")
            return draft

    def suggest_metadata(self, text: str) -> dict:
        """Return {'title': str, 'tags': [..], 'summary': str}"""
        if self.provider == "stub":
            import re
            import collections
            words = re.findall(r"[A-Za-z]{4,}", text.lower())
            common = [w for w, _ in collections.Counter(words).most_common(5)]
            title = ' '.join(text.strip().split()[:6]).strip().title() or "Untitled"
            return {"title": title, "tags": common[:3], "summary": ' '.join(text.strip().split()[:24])}
        try:
            out = self._chat(
                system="Act as an expert Zettelkasten librarian.",
                user=f"Given this note text, output JSON with keys title,tags,summary. Text:\n{text}",
                temperature=0.4,
                max_tokens=200,
            )
            import json
            data = json.loads(self._strip_json_fences(out))
            if "tags" in data and isinstance(data["tags"], str):
                data["tags"] = [t.strip() for t in data["tags"].split(",") if t.strip()]
            return data
        except Exception as e:
            print(f"[LLM] metadata error: {e}")
            return {"title": "Untitled", "tags": [], "summary": text[:200]}
