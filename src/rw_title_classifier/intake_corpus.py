"""Build unified intake+catalog manifest for editorial title MLP retrain."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import pandas as pd

from rw_title_classifier.config import (
    CLASS_NAME_SET,
    CLASS_NAMES,
    DATA_DIR,
    INTAKE_CORPUS_JSONL,
    INTAKE_MANIFEST_PATH,
    MANIFEST_PATH,
    SPLIT_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from rw_title_classifier.dataset_build import load_manifest

INTAKE_SUMMARY_PATH = DATA_DIR / "intake_manifest_summary.json"

WEIGHT_CLASSIFIED = 1.0
WEIGHT_UNCLASSIFIED = 0.5
WEIGHT_CATALOG = 0.4


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    return text in ("1", "true", "yes", "y")


def _as_optional_int(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in ("nan", "none", ""):
        return None
    try:
        return int(float(text))
    except (TypeError, ValueError):
        return None


def _normalize_source_id(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().split("|", 1)[0].strip()
    if not text or text.lower() in ("nan", "none"):
        return ""
    try:
        return str(int(float(text)))
    except (TypeError, ValueError):
        return text


def _assign_splits_stratified(
    labels: list[str],
    *,
    seed: int = SPLIT_SEED,
) -> list[str]:
    """Per-class 80/10/10 split assignment (stable within label)."""
    by_label: dict[str, list[int]] = {}
    for i, lab in enumerate(labels):
        by_label.setdefault(lab, []).append(i)
    out = [""] * len(labels)
    rng = random.Random(seed)
    for lab, idxs in sorted(by_label.items()):
        ids = list(idxs)
        rng.shuffle(ids)
        n = len(ids)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)
        # Ensure at least one test when n>=3 and ratios allow
        if n >= 3 and n_train + n_val >= n and TEST_RATIO > 0:
            n_train = max(1, n - 2)
            n_val = 1
        for j, idx in enumerate(ids):
            if j < n_train:
                out[idx] = "train"
            elif j < n_train + n_val:
                out[idx] = "val"
            else:
                out[idx] = "test"
        if n > 0 and not any(out[i] == "test" for i in ids) and TEST_RATIO > 0:
            out[ids[-1]] = "test"
        if n > 1 and not any(out[i] == "val" for i in ids) and VAL_RATIO > 0:
            # Prefer converting a train row
            for i in ids:
                if out[i] == "train":
                    out[i] = "val"
                    break
    return out


def load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def jsonl_to_intake_frames(
    rows: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (classified_df, unclassified_df) with train columns filled."""
    classified: list[dict] = []
    unclassified: list[dict] = []
    for raw in rows:
        fmt = (raw.get("final_content_format_name") or "").strip()
        if fmt not in CLASS_NAME_SET:
            continue
        status = (raw.get("final_moderation_status") or "").strip().lower()
        if status not in ("published", "to-review"):
            continue
        nid = int(float(raw["final_nid"]))
        is_classified = _as_bool(raw.get("classified"))
        if is_classified:
            title = (raw.get("classify_title") or "").strip()
            if not title:
                continue
            classified.append(
                {
                    "report_id": nid,
                    "nid": nid,
                    "title": title,
                    "format_name": fmt,
                    "format_id": raw.get("final_content_format_id") or "",
                    "label": fmt,
                    "has_file": 1 if _as_bool(raw.get("classify_has_file")) else 0,
                    "file_pagecount": _as_optional_int(raw.get("classify_file_page_count"))
                    or "",
                    "source_id": _normalize_source_id(raw.get("classify_source_id")),
                    "source_ids": _normalize_source_id(raw.get("classify_source_id")),
                    "source_shortnames": (raw.get("classify_source_shortname") or ""),
                    "date_created": raw.get("classify_revision_timestamp")
                    or raw.get("final_revision_timestamp")
                    or "",
                    "stratum": "classified",
                    "sample_weight": WEIGHT_CLASSIFIED,
                }
            )
        else:
            title = (raw.get("final_title") or "").strip()
            if not title:
                continue
            unclassified.append(
                {
                    "report_id": nid,
                    "nid": nid,
                    "title": title,
                    "format_name": fmt,
                    "format_id": raw.get("final_content_format_id") or "",
                    "label": fmt,
                    "has_file": 1 if _as_bool(raw.get("final_has_file")) else 0,
                    "file_pagecount": _as_optional_int(raw.get("final_file_page_count"))
                    or "",
                    "source_id": _normalize_source_id(raw.get("final_source_id")),
                    "source_ids": _normalize_source_id(raw.get("final_source_id")),
                    "source_shortnames": (raw.get("final_source_shortname") or ""),
                    "date_created": raw.get("final_revision_timestamp") or "",
                    "stratum": "unclassified",
                    "sample_weight": WEIGHT_UNCLASSIFIED,
                }
            )
    return pd.DataFrame(classified), pd.DataFrame(unclassified)


def catalog_frame_excluding(
    manifest_path: Path,
    exclude_ids: set[int],
) -> pd.DataFrame:
    cat = load_manifest(manifest_path)
    cat = cat.copy()
    cat["report_id"] = cat["report_id"].astype(int)
    cat = cat[~cat["report_id"].isin(exclude_ids)].reset_index(drop=True)
    # Keep only known 11-way labels
    cat = cat[cat["format_name"].astype(str).isin(CLASS_NAME_SET)].reset_index(drop=True)
    cat["nid"] = cat["report_id"]
    cat["label"] = cat["format_name"].astype(str)
    cat["stratum"] = "catalog"
    cat["sample_weight"] = WEIGHT_CATALOG
    if "source_id" not in cat.columns:
        cat["source_id"] = ""
    if "source_ids" not in cat.columns:
        cat["source_ids"] = cat.get("source_id", "")
    if "source_shortnames" not in cat.columns:
        cat["source_shortnames"] = ""
    if "date_created" not in cat.columns:
        cat["date_created"] = ""
    if "has_file" not in cat.columns:
        cat["has_file"] = 0
    if "file_pagecount" not in cat.columns:
        cat["file_pagecount"] = ""
    if "format_id" not in cat.columns:
        cat["format_id"] = ""
    return cat


def _apply_stratum_splits(df: pd.DataFrame, *, seed: int) -> pd.DataFrame:
    if df.empty:
        df = df.copy()
        df["split"] = []
        return df
    out = df.copy()
    labels = out["format_name"].astype(str).tolist()
    # Offset seed by stratum name hash for independence across strata
    stratum = str(out["stratum"].iloc[0])
    stratum_seed = seed + sum(ord(c) for c in stratum)
    out["split"] = _assign_splits_stratified(labels, seed=stratum_seed)
    return out


def build_intake_manifest(
    *,
    jsonl_path: Path = INTAKE_CORPUS_JSONL,
    catalog_manifest: Path = MANIFEST_PATH,
    out_path: Path = INTAKE_MANIFEST_PATH,
    summary_path: Path = INTAKE_SUMMARY_PATH,
    seed: int = SPLIT_SEED,
) -> pd.DataFrame:
    if not jsonl_path.exists():
        raise FileNotFoundError(f"JSONL corpus not found: {jsonl_path}")
    raw_rows = load_jsonl_rows(jsonl_path)
    classified, unclassified = jsonl_to_intake_frames(raw_rows)
    intake_ids = set(classified["report_id"].astype(int).tolist()) | set(
        unclassified["report_id"].astype(int).tolist()
    )
    catalog = catalog_frame_excluding(catalog_manifest, intake_ids)

    parts = [
        _apply_stratum_splits(classified, seed=seed),
        _apply_stratum_splits(unclassified, seed=seed),
        _apply_stratum_splits(catalog, seed=seed),
    ]
    cols = [
        "report_id",
        "nid",
        "title",
        "format_id",
        "format_name",
        "split",
        "label",
        "has_file",
        "file_pagecount",
        "source_shortnames",
        "date_created",
        "source_id",
        "source_ids",
        "stratum",
        "sample_weight",
    ]
    frames = []
    for part in parts:
        if part.empty:
            continue
        for c in cols:
            if c not in part.columns:
                part[c] = ""
        frames.append(part[cols])
    df = pd.concat(frames, ignore_index=True)
    # Ensure label index known
    df = df[df["label"].isin(CLASS_NAME_SET)].reset_index(drop=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    summary = {
        "n_total": int(len(df)),
        "jsonl_path": str(jsonl_path),
        "catalog_manifest": str(catalog_manifest),
        "weights": {
            "classified": WEIGHT_CLASSIFIED,
            "unclassified": WEIGHT_UNCLASSIFIED,
            "catalog": WEIGHT_CATALOG,
        },
        "by_stratum": {
            k: int(v) for k, v in df["stratum"].value_counts().to_dict().items()
        },
        "by_split": {k: int(v) for k, v in df["split"].value_counts().to_dict().items()},
        "by_stratum_split": {
            f"{s}/{sp}": int(n)
            for (s, sp), n in df.groupby(["stratum", "split"]).size().items()
        },
        "by_format": {
            k: int(v) for k, v in df["format_name"].value_counts().to_dict().items()
        },
        "classified_test_by_format": {
            k: int(v)
            for k, v in df.loc[
                (df["stratum"] == "classified") & (df["split"] == "test"),
                "format_name",
            ]
            .value_counts()
            .to_dict()
            .items()
        },
        "class_names": list(CLASS_NAMES),
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_path} ({len(df)} rows)")
    print(json.dumps(summary["by_stratum"], indent=2))
    print(f"Wrote {summary_path}")
    return df


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build intake+catalog manifest for editorial title retrain"
    )
    parser.add_argument("--jsonl", type=Path, default=INTAKE_CORPUS_JSONL)
    parser.add_argument("--catalog-manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--out", type=Path, default=INTAKE_MANIFEST_PATH)
    parser.add_argument("--summary", type=Path, default=INTAKE_SUMMARY_PATH)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args(argv)
    build_intake_manifest(
        jsonl_path=args.jsonl,
        catalog_manifest=args.catalog_manifest,
        out_path=args.out,
        summary_path=args.summary,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
