#!/usr/bin/env python3
"""Extract first-N pages text from downloaded PDFs, then unify content/."""

from __future__ import annotations

import argparse
from pathlib import Path

from rw_content_classifier.config import (
    CONTENT_QUEUE_PATH,
    PDF_MAX_PAGES,
    PDF_TEXT_DIR,
    PDFS_DIR,
)
from rw_content_classifier.fetch import progress_report, unify_content
from rw_content_classifier.fetch_pdf import extract_pdf_texts
from rw_content_classifier.queue import load_content_queue


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Extract PDF text (no download) and unify data/content/"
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
        help="Extract every *.pdf under pdfs-dir (ignore queue filter)",
    )
    parser.add_argument(
        "--skip-unify",
        action="store_true",
        help="Only extract; do not write data/content/",
    )
    args = parser.parse_args(argv)

    queue = load_content_queue(args.queue)
    has_file = queue["has_file"].map(
        lambda v: v
        if isinstance(v, bool)
        else str(v).strip().lower() in ("1", "true", "yes")
    )
    ids = None if args.all_pdfs else queue.loc[has_file, "report_id"].astype(int).tolist()

    extract_pdf_texts(
        ids,
        pdfs_dir=args.pdfs_dir,
        pdf_text_dir=args.pdf_text_dir,
        max_pages=args.max_pages,
        retry_failed=args.retry_failed,
    )
    if not args.skip_unify:
        unify_content(queue)
    progress_report(queue)


if __name__ == "__main__":
    main()
