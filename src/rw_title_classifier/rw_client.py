"""ReliefWeb API client for report title + format metadata."""

from __future__ import annotations

import time
from typing import Any, Iterator

import httpx

from rw_title_classifier.config import (
    API_PAGE_LIMIT,
    CLASS_NAME_SET,
    RELIEFWEB_API_APPNAME,
    RELIEFWEB_API_URL,
)

REPORT_FIELDS = [
    "id",
    "title",
    "format.id",
    "format.name",
    "date.created",
    "file.id",
    "file.pagecount",
    "source.id",
    "source.name",
    "source.shortname",
]


class ReliefWebError(RuntimeError):
    """Raised when the ReliefWeb API returns an error payload."""


class ReliefWebClient:
    """Thin POST client for /v2/reports with pagination."""

    def __init__(
        self,
        base_url: str | None = None,
        appname: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = (base_url or RELIEFWEB_API_URL).rstrip("/")
        self.appname = appname or RELIEFWEB_API_APPNAME
        if not self.appname:
            raise ValueError(
                "RELIEFWEB_API_APPNAME is required (set it in .env)"
            )
        self._client = httpx.Client(timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> ReliefWebClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _reports_url(self) -> str:
        return f"{self.base_url}/reports?appname={self.appname}"

    def search_reports(
        self,
        *,
        filter_body: dict[str, Any] | None = None,
        offset: int = 0,
        limit: int = API_PAGE_LIMIT,
        fields: list[str] | None = None,
        sort: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "fields": {"include": fields or REPORT_FIELDS},
            "sort": sort or ["id:asc"],
            "limit": limit,
            "offset": offset,
        }
        if filter_body is not None:
            payload["filter"] = filter_body
        last_error: Exception | None = None
        for attempt in range(5):
            try:
                response = self._client.post(self._reports_url(), json=payload)
                if response.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2**attempt)
                    continue
                response.raise_for_status()
                data = response.json()
                if "error" in data:
                    raise ReliefWebError(str(data["error"]))
                return data
            except (httpx.HTTPError, ReliefWebError) as exc:
                last_error = exc
                time.sleep(2**attempt)
        raise ReliefWebError(f"ReliefWeb request failed: {last_error}")

    def iter_reports(
        self,
        filter_body: dict[str, Any] | None = None,
        *,
        page_limit: int = API_PAGE_LIMIT,
        max_items: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        offset = 0
        fetched = 0
        while True:
            page = self.search_reports(
                filter_body=filter_body,
                offset=offset,
                limit=page_limit,
            )
            items = page.get("data") or []
            if not items:
                break
            for item in items:
                yield item
                fetched += 1
                if max_items is not None and fetched >= max_items:
                    return
            offset += len(items)
            total = int(page.get("totalCount") or 0)
            if offset >= total:
                break


def title_exists_filter() -> dict[str, Any]:
    return {"field": "title"}


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, dict):
        return list(value.values())
    if isinstance(value, list):
        return value
    return [value]


def _parse_file_fields(fields: dict[str, Any]) -> tuple[int, str]:
    files = _as_list(fields.get("file"))
    if not files:
        return 0, ""
    pagecounts: list[int] = []
    for entry in files:
        if not isinstance(entry, dict):
            continue
        raw = entry.get("pagecount")
        if raw is None or raw == "":
            continue
        try:
            pagecounts.append(int(raw))
        except (TypeError, ValueError):
            continue
    pagecount = str(max(pagecounts)) if pagecounts else ""
    return 1, pagecount


def _parse_date_created(fields: dict[str, Any]) -> str:
    """Return ISO date.created string, or empty if missing."""
    date_obj = fields.get("date")
    if isinstance(date_obj, dict):
        raw = date_obj.get("created")
    else:
        raw = date_obj
    if raw is None or (isinstance(raw, float) and str(raw) == "nan"):
        return ""
    text = str(raw).strip()
    if not text or text.lower() in ("nan", "none"):
        return ""
    return text


def _parse_sources(fields: dict[str, Any]) -> tuple[str, str, str]:
    """Return (first_source_id, all_source_ids, all_shortnames) pipe-joined."""
    sources = _as_list(fields.get("source"))
    ids: list[str] = []
    names: list[str] = []
    seen_ids: set[str] = set()
    seen_names: set[str] = set()
    for entry in sources:
        if not isinstance(entry, dict):
            continue
        raw_id = entry.get("id")
        if raw_id is not None and str(raw_id).strip() != "":
            try:
                sid = str(int(raw_id))
            except (TypeError, ValueError):
                sid = str(raw_id).strip()
            if sid and sid not in seen_ids:
                seen_ids.add(sid)
                ids.append(sid)
        name = str(entry.get("shortname") or entry.get("name") or "").strip()
        if name:
            key = name.lower()
            if key not in seen_names:
                seen_names.add(key)
                names.append(name)
    source_id = ids[0] if ids else ""
    source_ids = "|".join(ids)
    source_shortnames = "|".join(names)
    return source_id, source_ids, source_shortnames


def parse_report_item(item: dict[str, Any]) -> dict[str, Any] | None:
    fields = item.get("fields") or {}
    report_id = fields.get("id") or item.get("id")
    if report_id is None:
        return None
    title = str(fields.get("title") or "").strip()
    if not title:
        return None
    formats = _as_list(fields.get("format"))
    if not formats:
        return None
    first = formats[0] or {}
    if not isinstance(first, dict):
        return None
    format_id = first.get("id")
    format_name = str(first.get("name") or "").strip()
    if format_name not in CLASS_NAME_SET:
        return None
    has_file, file_pagecount = _parse_file_fields(fields)
    source_id, source_ids, source_shortnames = _parse_sources(fields)
    return {
        "report_id": int(report_id),
        "title": title,
        "format_id": int(format_id) if format_id is not None else "",
        "format_name": format_name,
        "date_created": _parse_date_created(fields),
        "has_file": has_file,
        "file_pagecount": file_pagecount,
        "source_id": source_id,
        "source_ids": source_ids,
        "source_shortnames": source_shortnames,
    }
