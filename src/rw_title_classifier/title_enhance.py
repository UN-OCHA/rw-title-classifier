"""Build metadata-enhanced titles for embedding."""

from __future__ import annotations

from typing import Any

import pandas as pd

# Bins for file.pagecount when prepending to titles (Model2Vec-friendly tokens).
PAGE_BIN_NONE = "none"
PAGE_BIN_UNKNOWN = "unknown"
PAGE_BIN_1 = "1"
PAGE_BIN_SHORT = "short"  # 2–8
PAGE_BIN_MEDIUM = "medium"  # 9–24
PAGE_BIN_LONG = "long"  # 25–64
PAGE_BIN_VLONG = "vlong"  # 65+

# Match predict-time reality: usually one source at create; extras are added later.
MAX_SOURCES_IN_TITLE = 1


def _as_bool_has_file(value: Any) -> bool:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("", "0", "false", "no", "nan", "none"):
            return False
        if text in ("1", "true", "yes"):
            return True
        return bool(text)
    return bool(value)


def _as_optional_int(value: Any) -> int | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in ("nan", "none"):
            return None
        try:
            return int(float(text))
        except ValueError:
            return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_source_shortnames(value: Any, *, max_sources: int = MAX_SOURCES_IN_TITLE) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, (list, tuple)):
        parts = [str(x).strip() for x in value]
    else:
        parts = [p.strip() for p in str(value).split("|")]
    out: list[str] = []
    seen: set[str] = set()
    for part in parts:
        if not part or part.lower() in ("nan", "none"):
            continue
        key = part.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(part)
        if len(out) >= max_sources:
            break
    return out


def pagecount_bin(has_file: bool, pagecount: int | None) -> str:
    """Map attachment presence + pagecount to a discrete token."""
    if not has_file:
        return PAGE_BIN_NONE
    if pagecount is None or pagecount <= 0:
        return PAGE_BIN_UNKNOWN
    if pagecount == 1:
        return PAGE_BIN_1
    if pagecount <= 8:
        return PAGE_BIN_SHORT
    if pagecount <= 24:
        return PAGE_BIN_MEDIUM
    if pagecount <= 64:
        return PAGE_BIN_LONG
    return PAGE_BIN_VLONG


def enhance_title(
    title: str,
    *,
    has_file: Any = False,
    file_pagecount: Any = None,
    source_shortnames: Any = "",
    max_sources: int = MAX_SOURCES_IN_TITLE,
) -> str:
    """
    Prepend source + page-bin tokens to a title.

    Example: ``[src=IOM] [pages=medium] Afghanistan: Flash Appeal``
    """
    text = (title or "").strip()
    if not text:
        return ""
    has = _as_bool_has_file(has_file)
    pages = _as_optional_int(file_pagecount)
    sources = parse_source_shortnames(source_shortnames, max_sources=max_sources)
    parts = [f"[src={name}]" for name in sources]
    parts.append(f"[pages={pagecount_bin(has, pages)}]")
    parts.append(text)
    return " ".join(parts)


def enhanced_titles_from_frame(frame: pd.DataFrame) -> list[str]:
    """Build enhanced titles for every row in a manifest/catalog frame."""
    titles = frame["title"].astype(str).tolist() if "title" in frame.columns else [""] * len(frame)
    has_files = (
        frame["has_file"].tolist() if "has_file" in frame.columns else [False] * len(frame)
    )
    pagecounts = (
        frame["file_pagecount"].tolist()
        if "file_pagecount" in frame.columns
        else [None] * len(frame)
    )
    sources = (
        frame["source_shortnames"].tolist()
        if "source_shortnames" in frame.columns
        else [""] * len(frame)
    )
    return [
        enhance_title(
            title,
            has_file=has_file,
            file_pagecount=pagecount,
            source_shortnames=source,
        )
        for title, has_file, pagecount, source in zip(
            titles, has_files, pagecounts, sources, strict=True
        )
    ]
