"""
ollama_compat.py
================
Drop-in replacement for the Anthropic client that routes calls to a
local Ollama server instead of the Anthropic API.

Mimics exactly the interface used in this codebase:

    client.messages.create(
        model=...,
        max_tokens=...,
        system=...,
        messages=[{"role": "user", "content": ...}],
    )
    → response.content[0].text

No API key required — runs entirely on your machine.

Recommended models (already present):
    gemma3:12b   — best quality for structured extraction (use this)
    llama3.1:8b  — faster, slightly lower quality
    mistral:7b   — good balance

Usage
-----
    from annotation_modeling.ollama_compat import OllamaClientWrapper, check_ollama
    check_ollama("gemma3:12b")          # raises if not available
    client = OllamaClientWrapper("gemma3:12b")
    # Pass client to generate_silver_labels_llm.py or PDFSectionSummarizer
    # exactly as you would pass anthropic.Anthropic(api_key=...)
"""
from __future__ import annotations

import json


# ── Response shims ─────────────────────────────────────────────────────────────

class _Content:
    """Mimics anthropic.types.ContentBlock — only .text is used."""
    __slots__ = ("text",)

    def __init__(self, text: str) -> None:
        self.text = text


class _OllamaResponse:
    """Mimics anthropic.types.Message — only .content[0].text is used."""
    __slots__ = ("content",)

    def __init__(self, text: str) -> None:
        self.content = [_Content(text)]


# ── Messages proxy ─────────────────────────────────────────────────────────────

class _OllamaMessages:
    """Mimics the anthropic client's .messages namespace."""

    def __init__(self, model: str, base_url: str) -> None:
        self._model = model
        self._base_url = base_url

    def create(
        self,
        model: str | None = None,       # ignored — wrapper always uses its own model
        max_tokens: int = 512,
        system: str = "",
        messages: list[dict] | None = None,
        **kwargs,
    ) -> _OllamaResponse:
        """
        Call Ollama /api/chat and return a response object compatible with
        the Anthropic client interface.

        Parameters match anthropic.Anthropic().messages.create() exactly
        so existing code requires zero modification.
        """
        import requests  # local import — only needed at call time

        full_messages: list[dict] = []
        if system:
            full_messages.append({"role": "system", "content": system})
        if messages:
            full_messages.extend(messages)

        payload = {
            "model": self._model,
            "messages": full_messages,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": 0.1,   # low temp → consistent structured extraction
                "top_p": 0.9,
            },
        }

        resp = requests.post(
            f"{self._base_url}/api/chat",
            json=payload,
            timeout=300,  # 5 min — first call may warm up the model
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["message"]["content"]
        return _OllamaResponse(text)


# ── Public wrapper ─────────────────────────────────────────────────────────────

class OllamaClientWrapper:
    """
    Drop-in replacement for ``anthropic.Anthropic`` that calls a local
    Ollama server.

    Parameters
    ----------
    model : str
        Ollama model tag, e.g. ``"gemma3:12b"``.
    base_url : str
        Ollama server URL.  Default: ``http://localhost:11434``
    """

    def __init__(
        self,
        model: str = "gemma3:12b",
        base_url: str = "http://localhost:11434",
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self.messages = _OllamaMessages(model=self._model, base_url=self._base_url)

    def check_connection(self) -> tuple[bool, str]:
        """
        Return (ok, message).
        ok=True if Ollama is running and the model is available.
        """
        import requests
        try:
            resp = requests.get(f"{self._base_url}/api/tags", timeout=5)
        except Exception as exc:
            return False, f"Ollama not reachable at {self._base_url}: {exc}"

        if resp.status_code != 200:
            return False, f"Ollama /api/tags returned HTTP {resp.status_code}"

        available = [m["name"] for m in resp.json().get("models", [])]
        # Match exact tag or base name (e.g. "gemma3:12b" matches "gemma3:12b")
        base = self._model.split(":")[0]
        found = any(m == self._model or m.startswith(base + ":") for m in available)
        if not found:
            return False, (
                f"Model '{self._model}' not found in Ollama. "
                f"Available: {', '.join(available) or '(none)'}. "
                f"Run: ollama pull {self._model}"
            )
        return True, f"Ollama OK — model '{self._model}' available"

    def __repr__(self) -> str:
        return f"OllamaClientWrapper(model={self._model!r}, base_url={self._base_url!r})"


# ── Convenience helper ─────────────────────────────────────────────────────────

def check_ollama(model: str = "gemma3:12b", base_url: str = "http://localhost:11434") -> None:
    """
    Raise SystemExit with a helpful message if Ollama is not running
    or the requested model is not available.  Call this at script startup.
    """
    wrapper = OllamaClientWrapper(model=model, base_url=base_url)
    ok, msg = wrapper.check_connection()
    if not ok:
        raise SystemExit(f"Ollama check failed: {msg}")
    print(f"[ollama_compat] {msg}", flush=True)
