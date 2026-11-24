"""Resume-safe PDF download (separate from text extract)."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from tqdm import tqdm

from rw_content_classifier.text_utils import char_count, word_count
from rw_content_classifier.config import (
    API_BATCH_SIZE,
    PDF_API_FIELDS,
    PDF_MAX_PAGES,
    PDF_TEXT_DIR,
    PDFS_DIR,
    PDFS_INDEX_PATH,
)

# Sidecar when API has no file URL (so we don't re-query forever)
NOURL_SUFFIX = ".nourl"


def pdf_path(report_id: int, pdfs_dir: Path = PDFS_DIR) -> Path:
    return pdfs_dir / f"{int(report_id)}.pdf"


def pdf_nourl_path(report_id: int, pdfs_dir: Path = PDFS_DIR) -> Path:
    return pdfs_dir / f"{int(report_id)}{NOURL_SUFFIX}"


def pdf_text_path(report_id: int, pdf_text_dir: Path = PDF_TEXT_DIR) -> Path:
    return pdf_text_dir / f"{int(report_id)}.txt"


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, dict):
        return list(value.values())
    if isinstance(value, list):
        return value
    return [value]


def first_file_url(fields: dict[str, Any]) -> str | None:
    """Return first attachment URL from ReliefWeb file field(s)."""
    files = _as_list(fields.get("file"))
    for entry in files:
        if not isinstance(entry, dict):
            continue
        url = entry.get("url") or entry.get("url-large") or entry.get("url-small")
        if url and str(url).strip():
            return str(url).strip()
    raw = fields.get("file")
    if isinstance(raw, dict) and raw.get("url"):
        return str(raw["url"]).strip()
    return None


def _download_to_partial(
    client: httpx.Client,
    url: str,
    partial: Path,
    final: Path,
) -> bool:
    """Stream download to ``.partial``, rename to ``final`` on success."""
    if final.exists() and final.stat().st_size > 0:
        return True
    if partial.exists():
        partial.unlink()
    try:
        with client.stream("GET", url, follow_redirects=True) as resp:
            if resp.status_code >= 400:
                return False
            with partial.open("wb") as out:
                for chunk in resp.iter_bytes(chunk_size=1024 * 64):
                    out.write(chunk)
        if partial.stat().st_size <= 0:
            partial.unlink(missing_ok=True)
            return False
        partial.replace(final)
        return True
    except Exception:
        partial.unlink(missing_ok=True)
        return False


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def download_pdfs(
    report_ids: list[int],
    *,
    pdfs_dir: Path = PDFS_DIR,
    index_path: Path = PDFS_INDEX_PATH,
    batch_size: int = API_BATCH_SIZE,
) -> dict[str, int]:
    """Download PDFs only (no extract). Resumable."""
    from rw_title_classifier.rw_client import ReliefWebClient

    pdfs_dir.mkdir(parents=True, exist_ok=True)
    index_path.parent.mkdir(parents=True, exist_ok=True)

    for p in pdfs_dir.glob("*.pdf.partial"):
        p.unlink(missing_ok=True)

    stats = {
        "requested": len(report_ids),
        "skipped": 0,
        "downloaded": 0,
        "failed": 0,
        "no_url": 0,
        "nourl_skipped": 0,
    }

    need: list[int] = []
    for rid in report_ids:
        rid = int(rid)
        final = pdf_path(rid, pdfs_dir)
        if final.exists() and final.stat().st_size > 0:
            stats["skipped"] += 1
            continue
        if pdf_nourl_path(rid, pdfs_dir).exists():
            stats["nourl_skipped"] += 1
            continue
        need.append(rid)

    if not need:
        print(
            f"PDF download: all done "
            f"(skipped={stats['skipped']} nourl={stats['nourl_skipped']})"
        )
        return stats

    now = datetime.now(timezone.utc).isoformat()
    http = httpx.Client(timeout=120.0, follow_redirects=True)
    try:
        with ReliefWebClient() as api, index_path.open("a", encoding="utf-8") as index_fp:
            # Resolve URLs in API batches, download with per-file progress.
            pbar = tqdm(total=len(need), desc="Download PDFs", unit="file")
            try:
                for start in range(0, len(need), batch_size):
                    chunk = need[start : start + batch_size]
                    page = api.search_reports(
                        filter_body={"field": "id", "value": chunk},
                        offset=0,
                        limit=len(chunk),
                        fields=PDF_API_FIELDS,
                    )
                    url_by_id: dict[int, str] = {}
                    for item in page.get("data") or []:
                        fields = item.get("fields") or {}
                        rid = fields.get("id") or item.get("id")
                        if rid is None:
                            continue
                        url = first_file_url(fields)
                        if url:
                            url_by_id[int(rid)] = url

                    for rid in chunk:
                        final_pdf = pdf_path(rid, pdfs_dir)
                        partial_pdf = Path(str(final_pdf) + ".partial")
                        url = url_by_id.get(rid)
                        pbar.set_postfix(id=str(rid), refresh=False)
                        if not url:
                            stats["no_url"] += 1
                            pdf_nourl_path(rid, pdfs_dir).write_text(
                                json.dumps({"report_id": rid, "fetched_at": now})
                                + "\n",
                                encoding="utf-8",
                            )
                            index_fp.write(
                                json.dumps(
                                    {
                                        "report_id": rid,
                                        "ok": False,
                                        "stage": "download",
                                        "reason": "no_url",
                                        "fetched_at": now,
                                    }
                                )
                                + "\n"
                            )
                            pbar.update(1)
                            continue

                        if final_pdf.exists() and final_pdf.stat().st_size > 0:
                            stats["skipped"] += 1
                            pbar.update(1)
                            continue

                        ok = _download_to_partial(http, url, partial_pdf, final_pdf)
                        if ok:
                            stats["downloaded"] += 1
                            index_fp.write(
                                json.dumps(
                                    {
                                        "report_id": rid,
                                        "ok": True,
                                        "stage": "download",
                                        "bytes": final_pdf.stat().st_size,
                                        "url_host": urlparse(url).netloc,
                                        "fetched_at": now,
                                    }
                                )
                                + "\n"
                            )
                        else:
                            stats["failed"] += 1
                            index_fp.write(
                                json.dumps(
                                    {
                                        "report_id": rid,
                                        "ok": False,
                                        "stage": "download",
                                        "reason": "download_failed",
                                        "url": url,
                                        "fetched_at": now,
                                    }
                                )
                                + "\n"
                            )
                        pbar.update(1)
            finally:
                pbar.close()
    finally:
        http.close()

    print(
        f"PDF download: downloaded={stats['downloaded']} skipped={stats['skipped']} "
        f"failed={stats['failed']} no_url={stats['no_url']} "
        f"nourl_skipped={stats['nourl_skipped']}"
    )
    return stats


def _silence_pdf_loggers() -> None:
    """Quiet pypdf/fontTools font-encoding warnings."""
    for name in (
        "pypdf",
        "pypdf.generic",
        "pypdf._cmap",
        "pypdf._page",
        "fontTools",
        "fontTools.ttLib",
    ):
        logging.getLogger(name).setLevel(logging.ERROR)


def extract_pdf_text(
    pdf_file: Path,
    *,
    max_pages: int = PDF_MAX_PAGES,
) -> str:
    """Extract plain text from the first ``max_pages`` pages.

    Returns empty string on corrupt/encrypted/unreadable PDFs so a single
    bad file never aborts a batch extract.
    """
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "pypdf is required for PDF extract. Install with: pip install -e '.[content]'"
        ) from exc

    _silence_pdf_loggers()
    try:
        reader = PdfReader(str(pdf_file))
        if getattr(reader, "is_encrypted", False):
            # Try empty user password (common for "restricted" RW PDFs).
            try:
                reader.decrypt("")
            except Exception:
                return ""
        parts: list[str] = []
        # Accessing .pages can raise (e.g. missing cryptography for AES).
        pages = reader.pages
        for page in pages[:max_pages]:
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            if text.strip():
                parts.append(text.strip())
        return "\n\n".join(parts).strip()
    except Exception:
        return ""


def extract_pdf_texts(
    report_ids: list[int] | None = None,
    *,
    pdfs_dir: Path = PDFS_DIR,
    pdf_text_dir: Path = PDF_TEXT_DIR,
    index_path: Path = PDFS_INDEX_PATH,
    max_pages: int = PDF_MAX_PAGES,
    retry_failed: bool = False,
) -> dict[str, int]:
    """Extract text from downloaded PDFs. Does not download. Resumable."""
    pdf_text_dir.mkdir(parents=True, exist_ok=True)
    for p in pdf_text_dir.glob("*.txt.partial"):
        p.unlink(missing_ok=True)

    if report_ids is None:
        report_ids = sorted(
            int(p.stem) for p in pdfs_dir.glob("*.pdf") if p.stem.isdigit()
        )

    stats = {
        "requested": len(report_ids),
        "skipped": 0,
        "ok": 0,
        "empty": 0,
        "no_pdf": 0,
        "nourl": 0,
    }
    now = datetime.now(timezone.utc).isoformat()
    index_path.parent.mkdir(parents=True, exist_ok=True)

    todo: list[int] = []
    for rid in report_ids:
        rid = int(rid)
        text_p = pdf_text_path(rid, pdf_text_dir)
        if text_p.exists() and not retry_failed:
            stats["skipped"] += 1
            continue
        if (
            text_p.exists()
            and retry_failed
            and text_p.read_text(encoding="utf-8").strip()
        ):
            stats["skipped"] += 1
            continue
        todo.append(rid)

    if not todo:
        print(f"PDF extract: all {stats['requested']} already present")
        return stats

    _silence_pdf_loggers()
    with index_path.open("a", encoding="utf-8") as index_fp:
        for rid in tqdm(todo, desc="Extract PDF text"):
            text_p = pdf_text_path(rid, pdf_text_dir)
            final_pdf = pdf_path(rid, pdfs_dir)
            nourl = pdf_nourl_path(rid, pdfs_dir)

            if nourl.exists() and not final_pdf.exists():
                stats["nourl"] += 1
                _write_text_atomic(text_p, "")
                index_fp.write(
                    json.dumps(
                        {
                            "report_id": rid,
                            "ok": False,
                            "stage": "extract",
                            "reason": "no_url",
                            "fetched_at": now,
                        }
                    )
                    + "\n"
                )
                continue

            if not final_pdf.exists() or final_pdf.stat().st_size <= 0:
                stats["no_pdf"] += 1
                # Leave no text marker so a later download can still be extracted
                continue

            text = extract_pdf_text(final_pdf, max_pages=max_pages)
            _write_text_atomic(text_p, text)
            empty = not bool(text.strip())
            if empty:
                stats["empty"] += 1
            else:
                stats["ok"] += 1
            index_fp.write(
                json.dumps(
                    {
                        "report_id": rid,
                        "ok": not empty,
                        "stage": "extract",
                        "bytes": final_pdf.stat().st_size,
                        "pages_extracted": max_pages,
                        "chars": char_count(text),
                        "words": word_count(text),
                        "empty": empty,
                        "fetched_at": now,
                    }
                )
                + "\n"
            )

    print(
        f"PDF extract: ok={stats['ok']} empty={stats['empty']} "
        f"skipped={stats['skipped']} no_pdf={stats['no_pdf']} nourl={stats['nourl']}"
    )
    return stats


def fetch_pdfs_and_extract(
    report_ids: list[int],
    *,
    pdfs_dir: Path = PDFS_DIR,
    pdf_text_dir: Path = PDF_TEXT_DIR,
    index_path: Path = PDFS_INDEX_PATH,
    batch_size: int = API_BATCH_SIZE,
    max_pages: int = PDF_MAX_PAGES,
    retry_failed: bool = False,
) -> dict[str, int]:
    """Backward-compatible: download then extract."""
    dl = download_pdfs(
        report_ids,
        pdfs_dir=pdfs_dir,
        index_path=index_path,
        batch_size=batch_size,
    )
    ex = extract_pdf_texts(
        report_ids,
        pdfs_dir=pdfs_dir,
        pdf_text_dir=pdf_text_dir,
        index_path=index_path,
        max_pages=max_pages,
        retry_failed=retry_failed,
    )
    return {**dl, **{f"extract_{k}": v for k, v in ex.items()}}


def main_extract(argv: list[str] | None = None) -> None:
    """CLI entry for extract-only script."""
    import argparse

    from rw_content_classifier.config import CONTENT_QUEUE_PATH
    from rw_content_classifier.queue import load_content_queue

    parser = argparse.ArgumentParser(
        description="Extract first-N pages text from downloaded PDFs (no download)"
    )
    parser.add_argument("--queue", type=Path, default=CONTENT_QUEUE_PATH)
    parser.add_argument("--pdfs-dir", type=Path, default=PDFS_DIR)
    parser.add_argument("--pdf-text-dir", type=Path, default=PDF_TEXT_DIR)
    parser.add_argument("--max-pages", type=int, default=PDF_MAX_PAGES)
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Re-extract when pdf_text exists but is empty",
    )
    parser.add_argument(
        "--all-pdfs",
        action="store_true",
        help="Extract every *.pdf under pdfs-dir (ignore queue)",
    )
    args = parser.parse_args(argv)

    if args.all_pdfs:
        ids = None
    else:
        queue = load_content_queue(args.queue)
        has_file = queue["has_file"].map(
            lambda v: v
            if isinstance(v, bool)
            else str(v).strip().lower() in ("1", "true", "yes")
        )
        ids = queue.loc[has_file, "report_id"].astype(int).tolist()

    extract_pdf_texts(
        ids,
        pdfs_dir=args.pdfs_dir,
        pdf_text_dir=args.pdf_text_dir,
        max_pages=args.max_pages,
        retry_failed=args.retry_failed,
    )
