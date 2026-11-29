"""Recherche locale deterministe utilisee par le RAG et le serveur MCP."""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from typing import Any

from tp_agentic_ai.config import DATA_DIR


def _tokens(text: str) -> set[str]:
    normalized = unicodedata.normalize("NFKD", text.lower())
    normalized = "".join(char for char in normalized if not unicodedata.combining(char))
    return set(re.findall(r"[a-z0-9-]{2,}", normalized))


@lru_cache(maxsize=1)
def load_manuals() -> list[dict[str, Any]]:
    return json.loads((DATA_DIR / "manuals.json").read_text(encoding="utf-8"))


def search_manuals(question: str, image_ref: str | None = None, k: int = 3) -> list[dict[str, Any]]:
    """Classe les passages par recouvrement lexical et correspondance d'image."""
    query_tokens = _tokens(question)
    ranked: list[tuple[float, dict[str, Any]]] = []
    for document in load_manuals():
        haystack = " ".join((document["product"], document["text"], document["figure"]))
        score = float(len(query_tokens & _tokens(haystack)))
        if image_ref and image_ref in document.get("image_refs", []):
            score += 20.0
        if document["product"].lower() in question.lower():
            score += 5.0
        ranked.append((score, document))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [{**doc, "score": score} for score, doc in ranked[:k] if score > 0]


def format_sources(documents: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"[{doc['product']}, p. {doc['page']}, {doc['figure']}] {doc['text']}"
        for doc in documents
    )
