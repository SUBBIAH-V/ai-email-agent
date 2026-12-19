from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

import requests


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    text = text.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


class LLMProvider:
    """Configurable LLM adapter supporting OpenAI, Anthropic, Gemini, Ollama, or rule-based mode."""

    def __init__(self, config: Dict[str, Any]) -> None:
        llm_cfg = config.get("llm", {})
        self.requested_provider = str(llm_cfg.get("provider", "auto")).lower()
        self.temperature = float(llm_cfg.get("temperature", 0.0))
        self.timeout_seconds = int(llm_cfg.get("timeout_seconds", 25))
        self.models = dict(llm_cfg.get("models", {}))
        self.active_provider = self._resolve_provider()

    def _resolve_provider(self) -> str:
        if self.requested_provider == "rule_based":
            return "rule_based"
        if self.requested_provider == "openai" and os.getenv("OPENAI_API_KEY"):
            return "openai"
        if self.requested_provider == "anthropic" and os.getenv("ANTHROPIC_API_KEY"):
            return "anthropic"
        if self.requested_provider == "gemini" and os.getenv("GEMINI_API_KEY"):
            return "gemini"
        if self.requested_provider == "ollama":
            return "ollama"

        if self.requested_provider == "auto":
            if os.getenv("OPENAI_API_KEY"):
                return "openai"
            if os.getenv("ANTHROPIC_API_KEY"):
                return "anthropic"
            if os.getenv("GEMINI_API_KEY"):
                return "gemini"
        return "rule_based"

    def is_llm_available(self) -> bool:
        return self.active_provider != "rule_based"

    def classify_email(
        self,
        subject: str,
        sender: str,
        body: str,
        attachments_text: str,
        categories: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Classify via the configured LLM provider. Returns None if unavailable or on failure."""
        if not self.is_llm_available():
            return None

        category_lines = "\n".join(
            f"- {c['name']}: {c.get('description', '')}" for c in categories
        )
        snippet_body = (body or "")[:2500]
        snippet_att = (attachments_text or "")[:1500]

        prompt = (
            "You are an enterprise email sorting agent.\n"
            "Classify the email below into EXACTLY ONE category from this list:\n"
            f"{category_lines}\n\n"
            "Return ONLY a JSON object with keys:\n"
            '{"category": "<exact category name>", "confidence": <float 0.0 to 1.0>, "reason": "<one short sentence>"}\n\n'
            f"From: {sender}\n"
            f"Subject: {subject}\n"
            f"Body:\n{snippet_body}\n"
            f"Attachments excerpt:\n{snippet_att}\n"
        )

        try:
            if self.active_provider == "openai":
                raw = self._call_openai(prompt)
            elif self.active_provider == "anthropic":
                raw = self._call_anthropic(prompt)
            elif self.active_provider == "gemini":
                raw = self._call_gemini(prompt)
            elif self.active_provider == "ollama":
                raw = self._call_ollama(prompt)
            else:
                return None
        except Exception:
            return None

        parsed = _extract_json_object(raw)
        if not parsed:
            return None

        cat_name = str(parsed.get("category", "")).strip()
        valid_names = {c["name"]: c["name"] for c in categories}
        valid_lower = {c["name"].lower(): c["name"] for c in categories}
        canonical = valid_names.get(cat_name) or valid_lower.get(cat_name.lower())
        if not canonical:
            return None

        try:
            confidence = max(0.0, min(1.0, float(parsed.get("confidence", 0.0))))
        except (ValueError, TypeError):
            confidence = 0.0

        return {
            "category": canonical,
            "confidence": confidence,
            "reason": str(parsed.get("reason", "Classified by LLM.")),
            "source": self.active_provider,
        }

    def _call_openai(self, prompt: str) -> str:
        api_key = os.getenv("OPENAI_API_KEY", "")
        model = os.getenv("OPENAI_MODEL", self.models.get("openai", "gpt-4o-mini"))
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "temperature": self.temperature,
                "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_object"},
            },
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    def _call_anthropic(self, prompt: str) -> str:
        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        model = os.getenv("ANTHROPIC_MODEL", self.models.get("anthropic", "claude-3-5-haiku-latest"))
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "max_tokens": 200,
                "temperature": self.temperature,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        return resp.json()["content"][0]["text"]

    def _call_gemini(self, prompt: str) -> str:
        api_key = os.getenv("GEMINI_API_KEY", "")
        model = os.getenv("GEMINI_MODEL", self.models.get("gemini", "gemini-2.0-flash"))
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        resp = requests.post(
            url,
            headers={"Content-Type": "application/json"},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": self.temperature, "responseMimeType": "application/json"},
            },
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"]

    def _call_ollama(self, prompt: str) -> str:
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        model = os.getenv("OLLAMA_MODEL", self.models.get("ollama", "llama3.2"))
        resp = requests.post(
            f"{base_url}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False, "format": "json"},
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        return resp.json().get("response", "")
