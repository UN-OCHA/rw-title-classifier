"""Shared text helpers for the title+content pilot (no body-package dependency)."""

from __future__ import annotations

import html
import re
from typing import Any

from rw_content_classifier.config import CONTENT_PREFIX_WORDS

_TAG_RE = re.compile(r"<[^>]+>", re.DOTALL)
_WS_RE = re.compile(r"[ \t\f\v]+")
_NL_RE = re.compile(r"\n{3,}")

WORD_BUCKET_ORDER = (
    "empty",
    "le50",
    "51_150",
    "151_400",
    "401_1000",
    "1001_2500",
    "gt2500",
)

# Minimal view table used by the content pilot (prefix_1024).
TEXT_VIEWS: dict[str, dict] = {
    "prefix_1024": {"kind": "prefix", "n": CONTENT_PREFIX_WORDS},
}


def _coerce_body_field(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("html", "value", "body", "text"):
            if key in value and value[key]:
                return str(value[key])
        return str(value.get("summary") or "")
    if isinstance(value, list):
        parts = [_coerce_body_field(v) for v in value]
        return "\n".join(p for p in parts if p)
    return str(value)


def html_to_text(raw: Any) -> str:
    """Strip tags, unescape entities, normalize whitespace."""
    text = _coerce_body_field(raw)
    if not text:
        return ""
    text = text.replace("<br>", "\n").replace("<br/>", "\n").replace("<br />", "\n")
    text = text.replace("</p>", "\n").replace("</div>", "\n").replace("</li>", "\n")
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _NL_RE.sub("\n\n", text)
    return text.strip()


def word_count(text: str) -> int:
    if not text or not text.strip():
        return 0
    return len(text.split())


def char_count(text: str) -> int:
    return len(text or "")


def apply_view(text: str, view_id: str) -> str:
    """Return the text slice for ``view_id`` (see TEXT_VIEWS)."""
    if view_id not in TEXT_VIEWS:
        raise ValueError(f"Unknown text view: {view_id!r}. Choose from {list(TEXT_VIEWS)}")
    spec = TEXT_VIEWS[view_id]
    kind = spec["kind"]
    words = (text or "").split()
    if not words:
        return ""
    if kind == "full":
        return " ".join(words)
    n = int(spec["n"])
    if kind == "prefix":
        return " ".join(words[:n])
    raise ValueError(f"Unknown view kind: {kind!r}")


def word_bucket(n_words: int) -> str:
    if n_words <= 0:
        return "empty"
    if n_words <= 50:
        return "le50"
    if n_words <= 150:
        return "51_150"
    if n_words <= 400:
        return "151_400"
    if n_words <= 1000:
        return "401_1000"
    if n_words <= 2500:
        return "1001_2500"
    return "gt2500"
