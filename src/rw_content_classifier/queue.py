"""Build stratified content work queue from catalog (3k/class default)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from rw_content_classifier.config import (
    CATALOG_PATH,
    CLASS_NAME_SET,
    CLASS_NAMES,
    CONTENT_QUEUE_PATH,
    DEFAULT_LIMIT_PER_CLASS,
    SPLIT_SEED,
)


def _as_bool_has_file(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in ("1", "true", "yes", "y")


def _parse_min_created(last_years: int | None, min_date: str | None) -> pd.Timestamp | None:
    if min_date:
        return pd.Timestamp(min_date, tz="UTC")
    if last_years is not None and last_years > 0:
        return pd.Timestamp.now(tz="UTC") - pd.DateOffset(years=int(last_years))
    return None


def build_content_queue(
    *,
    catalog_path: Path = CATALOG_PATH,
    out_path: Path = CONTENT_QUEUE_PATH,
    limit_per_class: int = DEFAULT_LIMIT_PER_CLASS,
    last_years: int | None = 10,
    min_date: str | None = None,
    seed: int = SPLIT_SEED,
    refresh: bool = False,
) -> pd.DataFrame:
    """Write content_queue.csv; keep existing queue unless ``refresh``."""
    if out_path.exists() and not refresh:
        print(f"Using existing queue: {out_path} (pass --refresh-queue to rebuild)")
        return pd.read_csv(out_path)

    if not catalog_path.exists():
        raise FileNotFoundError(f"Catalog not found: {catalog_path}")

    df = pd.read_csv(catalog_path)
    df["has_file"] = df["has_file"].map(_as_bool_has_file)
    df = df[df["format_name"].isin(CLASS_NAME_SET)].copy()

    min_created = _parse_min_created(last_years, min_date)
    if min_created is not None and "date_created" in df.columns:
        dates = pd.to_datetime(df["date_created"], utc=True, errors="coerce")
        df = df[dates >= min_created].copy()

    parts: list[pd.DataFrame] = []
    for i, name in enumerate(CLASS_NAMES):
        subset = df[df["format_name"] == name]
        if limit_per_class > 0 and len(subset) > limit_per_class:
            subset = subset.sample(n=limit_per_class, random_state=seed + i)
        parts.append(subset)

    out = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["report_id"])
    out = out.sort_values("report_id").reset_index(drop=True)
    queue = pd.DataFrame(
        {
            "report_id": out["report_id"].astype(int),
            "format_name": out["format_name"].astype(str),
            "has_file": out["has_file"].astype(bool),
            "file_pagecount": out.get("file_pagecount", ""),
            "source_id": out.get("source_id", "").fillna("").astype(str),
            "title": out.get("title", "").fillna("").astype(str),
            "date_created": out.get("date_created", "").fillna("").astype(str),
            "status": "pending",
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    queue.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(queue)} rows)")
    print(queue.groupby("format_name").size().to_string())
    print("has_file:\n", queue["has_file"].value_counts().to_string())
    return queue


def load_content_queue(path: Path = CONTENT_QUEUE_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Content queue not found: {path}")
    return pd.read_csv(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build stratified content_queue.csv (default 3k/class, last 10y)"
    )
    parser.add_argument("--catalog", type=Path, default=CATALOG_PATH)
    parser.add_argument("--out", type=Path, default=CONTENT_QUEUE_PATH)
    parser.add_argument("--limit-per-class", type=int, default=DEFAULT_LIMIT_PER_CLASS)
    parser.add_argument("--last-years", type=int, default=10)
    parser.add_argument("--min-date", type=str, default=None)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument(
        "--refresh-queue",
        action="store_true",
        help="Rebuild queue even if content_queue.csv exists",
    )
    args = parser.parse_args(argv)
    build_content_queue(
        catalog_path=args.catalog,
        out_path=args.out,
        limit_per_class=args.limit_per_class,
        last_years=args.last_years,
        min_date=args.min_date,
        seed=args.seed,
        refresh=args.refresh_queue,
    )


if __name__ == "__main__":
    main()
