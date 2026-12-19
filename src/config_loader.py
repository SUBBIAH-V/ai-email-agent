from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

import yaml

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


DEFAULT_CONFIG: Dict[str, Any] = {
    "classification": {
        "confidence_threshold": 0.65,
        "needs_review_folder": "Needs review",
        "categories": [],
    },
    "llm": {
        "provider": "auto",
        "temperature": 0.0,
        "max_retries": 2,
        "timeout_seconds": 25,
        "models": {
            "openai": "gpt-4o-mini",
            "anthropic": "claude-3-5-haiku-latest",
            "gemini": "gemini-2.0-flash",
            "ollama": "llama3.2",
        },
    },
    "storage": {
        "database_path": "data/email_agent.db",
        "emails_dir": "data/emails",
        "attachments_dir": "data/attachments",
    },
    "search": {
        "top_k": 5,
        "bm25_weight": 0.55,
        "semantic_weight": 0.45,
        "max_snippet_chars": 260,
    },
}


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load YAML configuration merged with defaults and environment overrides."""
    root = get_project_root()
    resolved_path = Path(config_path or os.getenv("CONFIG_PATH", root / "config.yaml"))
    if not resolved_path.is_absolute():
        resolved_path = root / resolved_path

    data: Dict[str, Any] = {}
    if resolved_path.exists():
        with resolved_path.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
            if isinstance(loaded, dict):
                data = loaded

    merged = {
        "classification": {**DEFAULT_CONFIG["classification"], **data.get("classification", {})},
        "llm": {**DEFAULT_CONFIG["llm"], **data.get("llm", {})},
        "storage": {**DEFAULT_CONFIG["storage"], **data.get("storage", {})},
        "search": {**DEFAULT_CONFIG["search"], **data.get("search", {})},
    }

    if "models" not in merged["llm"] or not isinstance(merged["llm"]["models"], dict):
        merged["llm"]["models"] = dict(DEFAULT_CONFIG["llm"]["models"])

    env_provider = os.getenv("LLM_PROVIDER")
    if env_provider:
        merged["llm"]["provider"] = env_provider.strip().lower()

    env_db = os.getenv("DATABASE_PATH")
    if env_db:
        merged["storage"]["database_path"] = env_db.strip()

    return merged


def get_category_names(config: Dict[str, Any], include_needs_review: bool = True) -> List[str]:
    names = [str(cat["name"]) for cat in config.get("classification", {}).get("categories", []) if cat.get("name")]
    if include_needs_review:
        review = str(config.get("classification", {}).get("needs_review_folder", "Needs review"))
        if review not in names:
            names.append(review)
    return names
