"""Build catalog → stratified sample → manifest."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from rw_title_classifier.config import (
    CATALOG_PATH,
    CLASS_NAMES,
    DATA_DIR,
    DEFAULT_LIMIT_PER_CLASS,
    MANIFEST_PATH,
    SPLIT_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from rw_title_classifier.rw_client import (
    ReliefWebClient,
    parse_report_item,
    title_exists_filter,
)

CATALOG_COLUMNS = [
    "report_id",
    "title",
    "format_id",
    "format_name",
    "date_created",
    "has_file",
    "file_pagecount",
    "source_id",
    "source_ids",
    "source_shortnames",
]

META_DEFAULTS = {
    "date_created": "",
    "has_file": 0,
    "file_pagecount": "",
    "source_id": "",
    "source_ids": "",
    "source_shortnames": "",
}

META_ENRICH_KEYS = tuple(META_DEFAULTS.keys())


def _assign_splits(report_ids: list[int], seed: int = SPLIT_SEED) -> dict[int, str]:
    ids = sorted(report_ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)
    splits: dict[int, str] = {}
    for i, rid in enumerate(ids):
        if i < n_train:
            splits[rid] = "train"
        elif i < n_train + n_val:
            splits[rid] = "val"
        else:
            splits[rid] = "test"
    if n > 0 and not any(s == "test" for s in splits.values()) and TEST_RATIO > 0:
        splits[ids[-1]] = "test"
    return splits


def sample_per_class(
    frame: pd.DataFrame,
    n: int,
    *,
    seed: int = SPLIT_SEED,
) -> pd.DataFrame:
    """Random sample up to ``n`` rows (or all if fewer / n<=0)."""
    if frame.empty:
        return frame.copy()
    if n <= 0 or len(frame) <= n:
        return frame.copy()
    return frame.sample(n=n, random_state=seed).reset_index(drop=True)


def build_catalog(*, refresh: bool = False, path: Path = CATALOG_PATH) -> pd.DataFrame:
    if path.exists() and not refresh:
        print(f"Using existing catalog: {path}")
        return load_catalog(path)

    rows: list[dict] = []
    with ReliefWebClient() as client:
        for item in tqdm(
            client.iter_reports(title_exists_filter()),
            desc="Catalog titles",
            unit="rep",
        ):
            row = parse_report_item(item)
            if row is not None:
                rows.append(row)

    if not rows:
        raise RuntimeError("No reports collected from ReliefWeb")

    df = (
        pd.DataFrame(rows)
        .drop_duplicates(subset=["report_id"], keep="first")
        .sort_values("report_id")
        .reset_index(drop=True)
    )
    for col in CATALOG_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[CATALOG_COLUMNS]
    save_catalog(df, path)
    print(f"Wrote catalog: {path} ({len(df)} rows)")
    print(df["format_name"].value_counts().to_string())
    return df


def save_catalog(df: pd.DataFrame, path: Path = CATALOG_PATH) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _ensure_meta_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col, default in META_DEFAULTS.items():
        if col not in out.columns:
            out[col] = default
    for col in CATALOG_COLUMNS:
        if col not in out.columns:
            out[col] = ""
    return out


def load_catalog(path: Path = CATALOG_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Catalog not found: {path}")
    return _ensure_meta_columns(pd.read_csv(path))


def enrich_reports_metadata(
    report_ids: list[int],
    *,
    batch_size: int = 500,
) -> dict[int, dict]:
    """Fetch date/file/source metadata for the given report IDs."""
    ids = sorted({int(i) for i in report_ids})
    out: dict[int, dict] = {}
    if not ids:
        return out
    with ReliefWebClient() as client:
        for start in tqdm(range(0, len(ids), batch_size), desc="Enrich metadata"):
            chunk = ids[start : start + batch_size]
            page = client.search_reports(
                filter_body={"field": "id", "value": chunk},
                offset=0,
                limit=len(chunk),
            )
            for item in page.get("data") or []:
                row = parse_report_item(item)
                if row is None:
                    continue
                out[int(row["report_id"])] = {
                    key: row[key] for key in META_ENRICH_KEYS
                }
    return out


def enrich_dataframe(df: pd.DataFrame, *, batch_size: int = 500) -> pd.DataFrame:
    """Fill date/file/source columns from the API for rows in ``df``."""
    out = _ensure_meta_columns(df)
    meta = enrich_reports_metadata(
        out["report_id"].astype(int).tolist(),
        batch_size=batch_size,
    )
    columns: dict[str, list] = {key: [] for key in META_ENRICH_KEYS}
    for rid in out["report_id"].astype(int).tolist():
        row = meta.get(rid)
        if row is None:
            for key, default in META_DEFAULTS.items():
                columns[key].append(default)
        else:
            for key in META_ENRICH_KEYS:
                columns[key].append(row[key])
    for key, values in columns.items():
        out[key] = values
    return out


def sample_from_catalog(
    catalog: pd.DataFrame,
    *,
    limit_per_class: int | None = DEFAULT_LIMIT_PER_CLASS,
    seed: int = SPLIT_SEED,
) -> pd.DataFrame:
    if catalog.empty:
        raise RuntimeError("Catalog is empty")

    parts: list[pd.DataFrame] = []
    for i, format_name in enumerate(CLASS_NAMES):
        subset = catalog[catalog["format_name"] == format_name]
        if subset.empty:
            continue
        label_seed = seed + i + 1
        if limit_per_class and limit_per_class > 0:
            parts.append(sample_per_class(subset, limit_per_class, seed=label_seed))
        else:
            parts.append(subset.copy())

    if not parts:
        raise RuntimeError("No rows selected from catalog")

    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(subset=["report_id"], keep="first")
    splits = _assign_splits(df["report_id"].tolist(), seed=seed)
    df["split"] = df["report_id"].map(splits)
    df["label"] = df["format_name"]
    return df.sort_values("report_id").reset_index(drop=True)


def save_manifest(df: pd.DataFrame, path: Path = MANIFEST_PATH) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_manifest(path: Path = MANIFEST_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    return _ensure_meta_columns(pd.read_csv(path))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build ReliefWeb title classifier dataset "
        "(catalog → stratified sample)"
    )
    parser.add_argument(
        "--limit-per-class",
        type=int,
        default=DEFAULT_LIMIT_PER_CLASS,
        help="Cap per format (default 15000). Use 0 for all.",
    )
    parser.add_argument(
        "--refresh-catalog",
        action="store_true",
        help="Refetch catalog from the ReliefWeb API",
    )
    parser.add_argument(
        "--catalog-only",
        action="store_true",
        help="Build/refresh catalog and stop",
    )
    parser.add_argument(
        "--sample-only",
        action="store_true",
        help="Resample manifest from existing catalog",
    )
    parser.add_argument(
        "--enrich-manifest",
        action="store_true",
        help="Fetch date/file/source metadata for the existing manifest and rewrite it",
    )
    parser.add_argument(
        "--enrich-batch-size",
        type=int,
        default=500,
        help="Report IDs per API request when enriching (default 500)",
    )
    args = parser.parse_args(argv)

    if args.limit_per_class is not None and args.limit_per_class < 0:
        raise SystemExit("--limit-per-class must be >= 0")

    if args.enrich_manifest:
        manifest = load_manifest()
        print(f"Enriching manifest: {MANIFEST_PATH} ({len(manifest)} rows)")
        enriched = enrich_dataframe(manifest, batch_size=args.enrich_batch_size)
        save_manifest(enriched)
        print(
            f"Wrote enriched manifest: {MANIFEST_PATH} "
            f"(has_file={int(enriched['has_file'].astype(int).sum())}/{len(enriched)})"
        )
        return

    if args.sample_only:
        catalog = load_catalog()
        print(f"Loaded catalog: {CATALOG_PATH} ({len(catalog)} rows)")
    else:
        catalog = build_catalog(refresh=args.refresh_catalog)
        if args.catalog_only:
            return

    df = sample_from_catalog(catalog, limit_per_class=args.limit_per_class)
    save_manifest(df)
    print(f"Wrote manifest: {MANIFEST_PATH} ({len(df)} rows)")
    print(df["label"].value_counts().to_string())
    print(df["split"].value_counts().to_string())


if __name__ == "__main__":
    main()
