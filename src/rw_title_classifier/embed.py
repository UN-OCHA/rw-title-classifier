"""Embed manifest titles with frozen Model2Vec; cache under data/embeddings/."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from model2vec import StaticModel
from tqdm import tqdm

from rw_title_classifier.config import (
    EMBEDDINGS_DIR,
    EMBEDDINGS_ENHANCED_DIR,
    MANIFEST_PATH,
    MODEL2VEC_NAME,
    TITLE_MODE_ENHANCED,
    TITLE_MODE_PLAIN,
)
from rw_title_classifier.dataset_build import load_manifest
from rw_title_classifier.title_enhance import enhanced_titles_from_frame


def load_encoder(model_name: str = MODEL2VEC_NAME) -> StaticModel:
    return StaticModel.from_pretrained(model_name)


def embeddings_dir_for_mode(title_mode: str) -> Path:
    mode = (title_mode or TITLE_MODE_PLAIN).lower().strip()
    if mode == TITLE_MODE_ENHANCED:
        return EMBEDDINGS_ENHANCED_DIR
    if mode == TITLE_MODE_PLAIN:
        return EMBEDDINGS_DIR
    raise ValueError(f"Unknown title_mode={title_mode!r}")


def embedding_paths(split: str, embeddings_dir: Path = EMBEDDINGS_DIR) -> tuple[Path, Path]:
    return (
        embeddings_dir / f"{split}_ids.npy",
        embeddings_dir / f"{split}_emb.npy",
    )


def titles_for_frame(frame: pd.DataFrame, *, title_mode: str) -> list[str]:
    mode = (title_mode or TITLE_MODE_PLAIN).lower().strip()
    if mode == TITLE_MODE_ENHANCED:
        return enhanced_titles_from_frame(frame)
    if mode == TITLE_MODE_PLAIN:
        return frame["title"].astype(str).tolist()
    raise ValueError(f"Unknown title_mode={title_mode!r}")


def embed_split(
    frame: pd.DataFrame,
    encoder: StaticModel,
    *,
    split: str,
    embeddings_dir: Path = EMBEDDINGS_DIR,
    title_mode: str = TITLE_MODE_PLAIN,
    batch_size: int = 512,
) -> None:
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    ids_path, emb_path = embedding_paths(split, embeddings_dir)

    report_ids = frame["report_id"].astype(int).tolist()
    titles = titles_for_frame(frame, title_mode=title_mode)

    existing: dict[int, np.ndarray] = {}
    if ids_path.exists() and emb_path.exists():
        old_ids = np.load(ids_path)
        old_emb = np.load(emb_path)
        for i, rid in enumerate(old_ids.tolist()):
            existing[int(rid)] = old_emb[i]

    missing_idx = [i for i, rid in enumerate(report_ids) if rid not in existing]
    if missing_idx:
        print(
            f"{split}: embedding {len(missing_idx)} / {len(report_ids)} "
            f"titles (mode={title_mode})"
        )
        for start in tqdm(range(0, len(missing_idx), batch_size), desc=f"embed-{split}"):
            chunk = missing_idx[start : start + batch_size]
            chunk_titles = [titles[i] for i in chunk]
            vectors = encoder.encode(chunk_titles, max_length=None)
            vectors = np.asarray(vectors, dtype=np.float32)
            for j, idx in enumerate(chunk):
                existing[report_ids[idx]] = vectors[j]
    else:
        print(f"{split}: all {len(report_ids)} embeddings cached (mode={title_mode})")

    ordered_ids = np.asarray(report_ids, dtype=np.int64)
    ordered_emb = np.stack([existing[rid] for rid in report_ids]).astype(np.float32)
    np.save(ids_path, ordered_ids)
    np.save(emb_path, ordered_emb)
    print(f"Wrote {ids_path} + {emb_path.name} shape={ordered_emb.shape}")


def load_split_embeddings(
    split: str,
    embeddings_dir: Path = EMBEDDINGS_DIR,
) -> tuple[np.ndarray, np.ndarray]:
    ids_path, emb_path = embedding_paths(split, embeddings_dir)
    if not ids_path.exists() or not emb_path.exists():
        raise FileNotFoundError(
            f"Missing embeddings for split={split} under {embeddings_dir}. "
            "Run embed first."
        )
    return np.load(ids_path), np.load(emb_path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Embed manifest titles with Model2Vec")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=MANIFEST_PATH,
        help="Path to manifest.csv",
    )
    parser.add_argument(
        "--model",
        default=MODEL2VEC_NAME,
        help="Model2Vec model id or local path",
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--enhanced",
        action="store_true",
        help="Embed metadata-enhanced titles into data/embeddings/enhanced/",
    )
    parser.add_argument(
        "--title-mode",
        choices=(TITLE_MODE_PLAIN, TITLE_MODE_ENHANCED),
        default=None,
        help="plain (default) or enhanced; --enhanced is a shortcut",
    )
    parser.add_argument(
        "--embeddings-dir",
        type=Path,
        default=None,
        help="Override output embeddings directory (e.g. data/embeddings/intake)",
    )
    args = parser.parse_args(argv)

    title_mode = args.title_mode or (
        TITLE_MODE_ENHANCED if args.enhanced else TITLE_MODE_PLAIN
    )
    embeddings_dir = args.embeddings_dir or embeddings_dir_for_mode(title_mode)

    df = load_manifest(args.manifest)
    if title_mode == TITLE_MODE_ENHANCED:
        n_with_file = int(pd.to_numeric(df["has_file"], errors="coerce").fillna(0).sum())
        if n_with_file == 0:
            print(
                "Warning: manifest has_file is all 0. "
                "Run: python scripts/build_dataset.py --enrich-manifest "
                "(or refresh the catalog) before embedding enhanced titles."
            )

    encoder = load_encoder(args.model)
    for split in ("train", "val", "test"):
        part = df[df["split"] == split].reset_index(drop=True)
        if part.empty:
            print(f"{split}: empty, skip")
            continue
        embed_split(
            part,
            encoder,
            split=split,
            embeddings_dir=embeddings_dir,
            title_mode=title_mode,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
