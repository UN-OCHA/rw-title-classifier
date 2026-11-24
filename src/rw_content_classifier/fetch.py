"""Orchestrate resume-safe HTML + PDF download (extract is a separate step)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from rw_content_classifier.config import (
    BODIES_DIR,
    CONTENT_DIR,
    CONTENT_QUEUE_PATH,
    PDF_TEXT_DIR,
    PDFS_DIR,
)
from rw_content_classifier.fetch_html import body_path, fetch_html_bodies
from rw_content_classifier.fetch_pdf import (
    download_pdfs,
    pdf_nourl_path,
    pdf_path,
    pdf_text_path,
)
from rw_content_classifier.queue import load_content_queue


def content_path(report_id: int, content_dir: Path = CONTENT_DIR) -> Path:
    return content_dir / f"{int(report_id)}.txt"


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _has_file_series(queue: pd.DataFrame) -> pd.Series:
    return queue["has_file"].map(
        lambda v: v
        if isinstance(v, bool)
        else str(v).strip().lower() in ("1", "true", "yes")
    )


def unify_content(
    queue: pd.DataFrame,
    *,
    bodies_dir: Path = BODIES_DIR,
    pdf_text_dir: Path = PDF_TEXT_DIR,
    content_dir: Path = CONTENT_DIR,
) -> dict[str, int]:
    """Write data/content/{id}.txt from body (preferred) or pdf_text. Resumable."""
    content_dir.mkdir(parents=True, exist_ok=True)
    stats = {"written": 0, "skipped": 0, "empty": 0, "body": 0, "pdf": 0}
    for row in queue.itertuples(index=False):
        rid = int(row.report_id)
        out = content_path(rid, content_dir)
        if out.exists() and out.read_text(encoding="utf-8").strip():
            stats["skipped"] += 1
            continue

        body_p = body_path(rid, bodies_dir)
        pdf_p = pdf_text_path(rid, pdf_text_dir)
        text = ""
        source = ""
        if body_p.exists():
            candidate = body_p.read_text(encoding="utf-8").strip()
            if candidate:
                text = candidate
                source = "body"
        if not text and pdf_p.exists():
            candidate = pdf_p.read_text(encoding="utf-8").strip()
            if candidate:
                text = candidate
                source = "pdf"

        _write_atomic(out, text)
        if text:
            stats["written"] += 1
            if source == "body":
                stats["body"] += 1
            else:
                stats["pdf"] += 1
        else:
            stats["empty"] += 1
    print(
        f"Content unify: written={stats['written']} "
        f"(body={stats['body']} pdf={stats['pdf']}) "
        f"skipped={stats['skipped']} empty={stats['empty']}"
    )
    return stats


def progress_report(
    queue: pd.DataFrame,
    *,
    content_dir: Path = CONTENT_DIR,
    pdfs_dir: Path = PDFS_DIR,
    pdf_text_dir: Path = PDF_TEXT_DIR,
) -> None:
    has_file = _has_file_series(queue)
    has_file_ids = queue.loc[has_file, "report_id"].astype(int).tolist()
    no_file_ids = queue.loc[~has_file, "report_id"].astype(int).tolist()

    bodies_ok = sum(
        1
        for rid in no_file_ids
        if body_path(rid).exists() and body_path(rid).read_text(encoding="utf-8").strip()
    )
    pdfs_ok = sum(
        1
        for rid in has_file_ids
        if pdf_path(rid, pdfs_dir).exists() and pdf_path(rid, pdfs_dir).stat().st_size > 0
    )
    nourl = sum(1 for rid in has_file_ids if pdf_nourl_path(rid, pdfs_dir).exists())
    pdf_text_ok = sum(
        1
        for rid in has_file_ids
        if pdf_text_path(rid, pdf_text_dir).exists()
        and pdf_text_path(rid, pdf_text_dir).read_text(encoding="utf-8").strip()
    )
    pdf_text_done = sum(
        1 for rid in has_file_ids if pdf_text_path(rid, pdf_text_dir).exists()
    )

    done = 0
    empty = 0
    missing = 0
    for rid in queue["report_id"].astype(int).tolist():
        path = content_path(rid, content_dir)
        if not path.exists():
            missing += 1
            continue
        if path.read_text(encoding="utf-8").strip():
            done += 1
        else:
            empty += 1
    total = len(queue)
    print(
        f"Progress:\n"
        f"  HTML bodies (no_file): {bodies_ok}/{len(no_file_ids)}\n"
        f"  PDFs downloaded:       {pdfs_ok}/{len(has_file_ids)} "
        f"(no_url markers={nourl})\n"
        f"  PDF text extracts:     {pdf_text_ok} non-empty / "
        f"{pdf_text_done} written / {len(has_file_ids)} has_file\n"
        f"  Unified content:       done={done} empty={empty} "
        f"missing={missing} total={total}"
        + (f" ({100.0 * done / total:.1f}% usable)" if total else "")
    )


def fetch_downloads(
    *,
    queue_path: Path = CONTENT_QUEUE_PATH,
) -> None:
    """Fetch HTML bodies + download PDFs only (no extract)."""
    queue = load_content_queue(queue_path)
    has_file = _has_file_series(queue)
    no_file_ids = queue.loc[~has_file, "report_id"].astype(int).tolist()
    has_file_ids = queue.loc[has_file, "report_id"].astype(int).tolist()

    print(f"Queue: {len(queue)} (no_file={len(no_file_ids)} has_file={len(has_file_ids)})")
    if no_file_ids:
        fetch_html_bodies(no_file_ids)
    if has_file_ids:
        download_pdfs(has_file_ids)

    # HTML fallback for has_file with no PDF and no .nourl (rare)
    need_html_fallback = []
    for rid in has_file_ids:
        if pdf_path(rid).exists() and pdf_path(rid).stat().st_size > 0:
            continue
        if pdf_nourl_path(rid).exists():
            continue
        bp = body_path(rid)
        if bp.exists() and bp.read_text(encoding="utf-8").strip():
            continue
        need_html_fallback.append(rid)
    if need_html_fallback:
        print(
            f"HTML fallback for {len(need_html_fallback)} has_file rows "
            "still missing a PDF"
        )
        fetch_html_bodies(need_html_fallback)

    progress_report(queue)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Resume-safe fetch of HTML bodies + PDF downloads for content_queue. "
            "PDF text extract is a separate step: scripts/extract_pdf_text.py"
        )
    )
    parser.add_argument("--queue", type=Path, default=CONTENT_QUEUE_PATH)
    parser.add_argument(
        "--progress-only",
        action="store_true",
        help="Only print progress counts",
    )
    args = parser.parse_args(argv)
    if args.progress_only:
        progress_report(load_content_queue(args.queue))
        return
    fetch_downloads(queue_path=args.queue)


if __name__ == "__main__":
    main()
