"""Embed titles and content (prefix_1024) for the multimodal pilot."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from model2vec import StaticModel
from tqdm import tqdm

from rw_content_classifier.text_utils import apply_view
from rw_content_classifier.config import (
    CONTENT_MANIFEST_PATH,
    CONTENT_DIR,
    CONTENT_PREFIX_WORDS,
    CONTENT_VIEW,
    EMBEDDINGS_BODY_DIR,
    EMBEDDINGS_TITLE_DIR,
    MODEL2VEC_NAME,
)
from rw_content_classifier.dataset import load_content_manifest
from rw_content_classifier.fetch import content_path


def load_encoder(model_name: str = MODEL2VEC_NAME) -> StaticModel:
    return StaticModel.from_pretrained(model_name)


def embedding_paths(split: str, embeddings_dir: Path) -> tuple[Path, Path]:
    return (
        embeddings_dir / f"{split}_ids.npy",
        embeddings_dir / f"{split}_emb.npy",
    )


def load_split_embeddings(
    split: str, embeddings_dir: Path
) -> tuple[np.ndarray, np.ndarray]:
    ids_path, emb_path = embedding_paths(split, embeddings_dir)
    if not ids_path.exists() or not emb_path.exists():
        raise FileNotFoundError(f"Missing embeddings under {embeddings_dir} for {split}")
    return np.load(ids_path), np.load(emb_path)


def _embed_texts(
    report_ids: list[int],
    texts: list[str],
    encoder: StaticModel,
    *,
    split: str,
    embeddings_dir: Path,
    batch_size: int,
    label: str,
) -> None:
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    ids_path, emb_path = embedding_paths(split, embeddings_dir)

    existing: dict[int, np.ndarray] = {}
    if ids_path.exists() and emb_path.exists():
        old_ids = np.load(ids_path)
        old_emb = np.load(emb_path)
        for i, rid in enumerate(old_ids.tolist()):
            existing[int(rid)] = old_emb[i]

    missing_idx = [i for i, rid in enumerate(report_ids) if rid not in existing]
    if missing_idx:
        print(f"{label}/{split}: embedding {len(missing_idx)} / {len(report_ids)}")
        for start in tqdm(
            range(0, len(missing_idx), batch_size), desc=f"embed-{label}-{split}"
        ):
            chunk = missing_idx[start : start + batch_size]
            chunk_texts = [texts[i] for i in chunk]
            vectors = np.asarray(
                encoder.encode(chunk_texts, max_length=None), dtype=np.float32
            )
            for j, idx in enumerate(chunk):
                existing[report_ids[idx]] = vectors[j]
    else:
        print(f"{label}/{split}: all {len(report_ids)} cached")

    ordered_ids = np.asarray(report_ids, dtype=np.int64)
    ordered_emb = np.stack([existing[rid] for rid in report_ids]).astype(np.float32)
    np.save(ids_path, ordered_ids)
    np.save(emb_path, ordered_emb)
    print(f"Wrote {ids_path} + {emb_path.name} shape={ordered_emb.shape}")


def embed_manifest(
    *,
    manifest_path: Path = CONTENT_MANIFEST_PATH,
    content_dir: Path = CONTENT_DIR,
    title_dir: Path = EMBEDDINGS_TITLE_DIR,
    content_emb_dir: Path = EMBEDDINGS_BODY_DIR,
    model_name: str = MODEL2VEC_NAME,
    batch_size: int = 64,
) -> None:
    df = load_content_manifest(manifest_path)
    encoder = load_encoder(model_name)
    view_id = CONTENT_VIEW
    # Ensure prefix_1024 exists in TEXT_VIEWS
    assert view_id == f"prefix_{CONTENT_PREFIX_WORDS}" or view_id == "prefix_1024"

    for split in ("train", "val", "test"):
        part = df[df["split"] == split].reset_index(drop=True)
        if part.empty:
            continue
        report_ids = part["report_id"].astype(int).tolist()
        titles = part["title"].astype(str).tolist()
        contents = []
        for rid in report_ids:
            raw = content_path(rid, content_dir).read_text(encoding="utf-8")
            contents.append(apply_view(raw, view_id))

        _embed_texts(
            report_ids,
            titles,
            encoder,
            split=split,
            embeddings_dir=title_dir,
            batch_size=batch_size,
            label="title",
        )
        _embed_texts(
            report_ids,
            contents,
            encoder,
            split=split,
            embeddings_dir=content_emb_dir,
            batch_size=batch_size,
            label="content",
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Embed titles + prefix_1024 content for multimodal pilot"
    )
    parser.add_argument("--manifest", type=Path, default=CONTENT_MANIFEST_PATH)
    parser.add_argument("--content-dir", type=Path, default=CONTENT_DIR)
    parser.add_argument("--title-dir", type=Path, default=EMBEDDINGS_TITLE_DIR)
    parser.add_argument("--content-emb-dir", type=Path, default=EMBEDDINGS_BODY_DIR)
    parser.add_argument("--model", default=MODEL2VEC_NAME)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(argv)
    embed_manifest(
        manifest_path=args.manifest,
        content_dir=args.content_dir,
        title_dir=args.title_dir,
        content_emb_dir=args.content_emb_dir,
        model_name=args.model,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
