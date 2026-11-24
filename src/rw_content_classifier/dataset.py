"""Build content_manifest from queue + non-empty unified content."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from rw_content_classifier.text_utils import char_count, word_count
from rw_content_classifier.config import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    CONTENT_DIR,
    CONTENT_MANIFEST_PATH,
    CONTENT_QUEUE_PATH,
    SPLIT_SEED,
    TRAIN_RATIO,
    VAL_RATIO,
)
from rw_content_classifier.fetch import content_path
from rw_content_classifier.fetch_html import body_path
from rw_content_classifier.fetch_pdf import pdf_text_path
from rw_content_classifier.queue import load_content_queue


def assign_splits(
    ids: list[int],
    *,
    seed: int = SPLIT_SEED,
) -> dict[int, str]:
    rng_ids = pd.Series(ids).sample(frac=1.0, random_state=seed).astype(int).tolist()
    n = len(rng_ids)
    n_train = int(round(n * TRAIN_RATIO))
    n_val = int(round(n * VAL_RATIO))
    splits: dict[int, str] = {}
    for i, rid in enumerate(rng_ids):
        if i < n_train:
            splits[rid] = "train"
        elif i < n_train + n_val:
            splits[rid] = "val"
        else:
            splits[rid] = "test"
    if n >= 3 and "test" not in splits.values():
        splits[rng_ids[-1]] = "test"
    return splits


def _content_source(rid: int) -> str:
    body_p = body_path(rid)
    pdf_p = pdf_text_path(rid)
    body_ok = body_p.exists() and bool(body_p.read_text(encoding="utf-8").strip())
    pdf_ok = pdf_p.exists() and bool(pdf_p.read_text(encoding="utf-8").strip())
    if body_ok:
        return "body"
    if pdf_ok:
        return "pdf"
    return "none"


def build_content_manifest(
    *,
    queue_path: Path = CONTENT_QUEUE_PATH,
    content_dir: Path = CONTENT_DIR,
    out_path: Path = CONTENT_MANIFEST_PATH,
    seed: int = SPLIT_SEED,
) -> pd.DataFrame:
    queue = load_content_queue(queue_path)
    rows: list[dict] = []
    skipped_empty = 0
    for row in queue.itertuples(index=False):
        rid = int(row.report_id)
        path = content_path(rid, content_dir)
        if not path.exists():
            skipped_empty += 1
            continue
        text = path.read_text(encoding="utf-8")
        wc = word_count(text)
        if wc <= 0:
            skipped_empty += 1
            continue
        has_file = row.has_file
        if not isinstance(has_file, bool):
            has_file = str(has_file).strip().lower() in ("1", "true", "yes")
        fmt = str(row.format_name)
        if fmt not in CLASS_TO_IDX:
            continue
        rows.append(
            {
                "report_id": rid,
                "format_name": fmt,
                "label": int(CLASS_TO_IDX[fmt]),
                "title": str(getattr(row, "title", "") or ""),
                "source_id": str(getattr(row, "source_id", "") or ""),
                "has_file": bool(has_file),
                "file_pagecount": getattr(row, "file_pagecount", "") or "",
                "date_created": str(getattr(row, "date_created", "") or ""),
                "word_count": wc,
                "char_count": char_count(text),
                "content_source": _content_source(rid),
            }
        )

    if not rows:
        raise SystemExit(
            "No non-empty content found. Run scripts/fetch_content.py first."
        )

    df = pd.DataFrame(rows)
    split_maps: dict[int, str] = {}
    for name in CLASS_NAMES:
        subset_ids = df.loc[df["format_name"] == name, "report_id"].astype(int).tolist()
        if not subset_ids:
            continue
        salt = int(hashlib.md5(name.encode("utf-8")).hexdigest()[:8], 16) % 10_000
        split_maps.update(assign_splits(subset_ids, seed=seed + salt))
    df["split"] = df["report_id"].astype(int).map(split_maps)
    df = df[df["split"].notna()].copy()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "report_id",
        "format_name",
        "label",
        "split",
        "title",
        "source_id",
        "has_file",
        "file_pagecount",
        "word_count",
        "char_count",
        "content_source",
        "date_created",
    ]
    df[cols].to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(df)} rows; skipped_empty/missing={skipped_empty})")
    print("Per-class counts:")
    print(df["format_name"].value_counts().to_string())
    print("content_source:")
    print(df["content_source"].value_counts().to_string())
    print(df.groupby(["format_name", "split"]).size().unstack(fill_value=0))
    return df


def load_content_manifest(path: Path = CONTENT_MANIFEST_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Content manifest not found: {path}")
    return pd.read_csv(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build content_manifest.csv from queue + non-empty content"
    )
    parser.add_argument("--queue", type=Path, default=CONTENT_QUEUE_PATH)
    parser.add_argument("--content-dir", type=Path, default=CONTENT_DIR)
    parser.add_argument("--out", type=Path, default=CONTENT_MANIFEST_PATH)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args(argv)
    build_content_manifest(
        queue_path=args.queue,
        content_dir=args.content_dir,
        out_path=args.out,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
