"""Resume-safe HTML body fetch for content queue (no_file rows)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tqdm import tqdm

from rw_content_classifier.text_utils import char_count, html_to_text, word_count
from rw_content_classifier.config import (
    API_BATCH_SIZE,
    BODIES_DIR,
    BODIES_INDEX_PATH,
    BODY_API_FIELDS,
)


def body_path(report_id: int, bodies_dir: Path = BODIES_DIR) -> Path:
    return bodies_dir / f"{int(report_id)}.txt"


def _extract_body(item: dict[str, Any]) -> tuple[int | None, str]:
    fields = item.get("fields") or {}
    report_id = fields.get("id") or item.get("id")
    if report_id is None:
        return None, ""
    return int(report_id), html_to_text(fields.get("body"))


def fetch_html_bodies(
    report_ids: list[int],
    *,
    bodies_dir: Path = BODIES_DIR,
    index_path: Path = BODIES_INDEX_PATH,
    batch_size: int = API_BATCH_SIZE,
) -> dict[str, int]:
    """Fetch bodies; skip existing non-empty files. Resumable."""
    from rw_title_classifier.rw_client import ReliefWebClient

    bodies_dir.mkdir(parents=True, exist_ok=True)
    index_path.parent.mkdir(parents=True, exist_ok=True)

    todo: list[int] = []
    skipped = 0
    for rid in report_ids:
        path = body_path(rid, bodies_dir)
        if path.exists() and path.stat().st_size > 0 and path.read_text(encoding="utf-8").strip():
            skipped += 1
        else:
            todo.append(int(rid))

    stats = {
        "requested": len(report_ids),
        "skipped_existing": skipped,
        "fetched": 0,
        "empty": 0,
        "missing": 0,
    }
    if not todo:
        print(f"HTML: all {stats['requested']} already present under {bodies_dir}")
        return stats

    now = datetime.now(timezone.utc).isoformat()
    with ReliefWebClient() as client, index_path.open("a", encoding="utf-8") as index_fp:
        for start in tqdm(range(0, len(todo), batch_size), desc="Fetch HTML bodies"):
            chunk = todo[start : start + batch_size]
            page = client.search_reports(
                filter_body={"field": "id", "value": chunk},
                offset=0,
                limit=len(chunk),
                fields=BODY_API_FIELDS,
            )
            found: set[int] = set()
            for item in page.get("data") or []:
                rid, text = _extract_body(item)
                if rid is None:
                    continue
                found.add(rid)
                path = body_path(rid, bodies_dir)
                # Write via temp then replace for interrupt safety
                tmp = path.with_suffix(".txt.partial")
                tmp.write_text(text, encoding="utf-8")
                tmp.replace(path)
                empty = not bool(text.strip())
                if empty:
                    stats["empty"] += 1
                stats["fetched"] += 1
                index_fp.write(
                    json.dumps(
                        {
                            "report_id": rid,
                            "chars": char_count(text),
                            "words": word_count(text),
                            "empty": empty,
                            "fetched_at": now,
                            "source": "html",
                        }
                    )
                    + "\n"
                )
            for rid in set(chunk) - found:
                stats["missing"] += 1
                path = body_path(rid, bodies_dir)
                if not path.exists():
                    tmp = path.with_suffix(".txt.partial")
                    tmp.write_text("", encoding="utf-8")
                    tmp.replace(path)
                    index_fp.write(
                        json.dumps(
                            {
                                "report_id": rid,
                                "chars": 0,
                                "words": 0,
                                "empty": True,
                                "fetched_at": now,
                                "missing_from_api": True,
                                "source": "html",
                            }
                        )
                        + "\n"
                    )

    print(
        f"HTML: fetched={stats['fetched']} empty={stats['empty']} "
        f"missing={stats['missing']} skipped={stats['skipped_existing']}"
    )
    return stats
