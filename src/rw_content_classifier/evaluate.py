"""Head-to-head: title+content MLP vs title-only side-features on same test IDs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from rw_content_classifier.config import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    CLASS_TO_IDX,
    CONTENT_MANIFEST_PATH,
    EMBEDDINGS_BODY_DIR,
    EMBEDDINGS_TITLE_DIR,
    MODEL2VEC_NAME,
    TITLE_MODEL_DEFAULT,
)
from rw_content_classifier.dataset import load_content_manifest
from rw_content_classifier.embed import load_encoder, load_split_embeddings
from rw_content_classifier.side_features import as_optional_int
from rw_content_classifier.train import (
    _align_embeddings,
    _labels_for_ids,
    _meta_lookup,
    build_side_matrix,
)
from rw_title_classifier.side_features import (
    build_side_vector,
    make_source_hasher,
)


def _score(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    per_class = f1_score(
        y_true,
        y_pred,
        average=None,
        labels=list(range(len(CLASS_NAMES))),
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class_f1": {
            name: float(s) for name, s in zip(CLASS_NAMES, per_class)
        },
        "n": int(len(y_true)),
    }


def _title_only_preds(
    manifest: pd.DataFrame,
    test_ids: np.ndarray,
    *,
    title_model_path: Path,
    encoder,
    batch_size: int = 64,
) -> np.ndarray:
    bundle = joblib.load(title_model_path)
    model = bundle["model"]
    class_names = list(bundle.get("class_names") or CLASS_NAMES)
    name_to_idx = {n: i for i, n in enumerate(class_names)}
    source_hasher = bundle.get("source_hasher") or make_source_hasher(
        int(bundle.get("source_hash_dim") or 16)
    )

    by_id = {
        int(r.report_id): r for r in manifest.itertuples(index=False)
    }
    titles: list[str] = []
    metas: list[dict] = []
    for rid in test_ids.tolist():
        row = by_id[int(rid)]
        titles.append(str(row.title or ""))
        has_file = row.has_file
        if not isinstance(has_file, bool):
            has_file = str(has_file).strip().lower() in ("1", "true", "yes")
        metas.append(
            {
                "has_file": bool(has_file),
                "file_pagecount": as_optional_int(getattr(row, "file_pagecount", None)),
                "source_id": getattr(row, "source_id", "") or "",
            }
        )

    preds: list[int] = []
    for start in range(0, len(titles), batch_size):
        chunk_titles = titles[start : start + batch_size]
        chunk_meta = metas[start : start + batch_size]
        emb = np.asarray(encoder.encode(chunk_titles, max_length=None), dtype=np.float32)
        sides = np.stack(
            [
                build_side_vector(
                    has_file=m["has_file"],
                    file_pagecount=m["file_pagecount"],
                    source_id=m["source_id"],
                    source_hasher=source_hasher,
                )
                for m in chunk_meta
            ]
        ).astype(np.float32)
        x = np.concatenate([emb, sides], axis=1)
        if hasattr(model, "predict_proba"):
            idxs = np.argmax(model.predict_proba(x), axis=1)
        else:
            idxs = model.predict(x)
        for i in idxs:
            label = class_names[int(i)]
            preds.append(int(CLASS_TO_IDX.get(label, name_to_idx.get(label, 0))))
    return np.asarray(preds, dtype=np.int64)


def evaluate_vs_title(
    *,
    manifest_path: Path = CONTENT_MANIFEST_PATH,
    multimodal_model_path: Path | None = None,
    title_model_path: Path = TITLE_MODEL_DEFAULT,
    title_dir: Path = EMBEDDINGS_TITLE_DIR,
    content_emb_dir: Path = EMBEDDINGS_BODY_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    batch_size: int = 64,
) -> dict:
    multimodal_model_path = multimodal_model_path or (artifacts_dir / "model.joblib")
    if not multimodal_model_path.exists():
        raise FileNotFoundError(
            f"Multimodal model not found: {multimodal_model_path}. Train first."
        )
    if not title_model_path.exists():
        raise FileNotFoundError(f"Title model not found: {title_model_path}")

    manifest = load_content_manifest(manifest_path)
    test = manifest[manifest["split"] == "test"].reset_index(drop=True)
    test_ids = test["report_id"].astype(int).to_numpy()
    y_true = _labels_for_ids(manifest, test_ids)

    # Multimodal preds from cached embeddings
    mm_bundle = joblib.load(multimodal_model_path)
    mm_model = mm_bundle["model"]
    meta_by_id = _meta_lookup(manifest)
    t_ids, t_emb = load_split_embeddings("test", title_dir)
    c_ids, c_emb = load_split_embeddings("test", content_emb_dir)
    te_t, te_c = _align_embeddings(test_ids, t_ids, t_emb, c_ids, c_emb)
    side = build_side_matrix(test_ids, meta_by_id)
    x = np.concatenate([te_t, te_c, side], axis=1)
    if hasattr(mm_model, "predict_proba"):
        mm_pred = np.argmax(mm_model.predict_proba(x), axis=1).astype(np.int64)
    else:
        mm_pred = np.asarray(mm_model.predict(x), dtype=np.int64)

    encoder = load_encoder(mm_bundle.get("encoder") or MODEL2VEC_NAME)
    title_pred = _title_only_preds(
        manifest,
        test_ids,
        title_model_path=title_model_path,
        encoder=encoder,
        batch_size=batch_size,
    )

    title_scores = _score(y_true, title_pred)
    mm_scores = _score(y_true, mm_pred)
    result = {
        "n_test": int(len(test_ids)),
        "title_model": str(title_model_path),
        "multimodal_model": str(multimodal_model_path),
        "title_only": title_scores,
        "title_content": mm_scores,
        "delta_macro_f1": mm_scores["macro_f1"] - title_scores["macro_f1"],
        "delta_accuracy": mm_scores["accuracy"] - title_scores["accuracy"],
        "go_no_go_hint": (
            "go"
            if (mm_scores["macro_f1"] - title_scores["macro_f1"]) >= 0.02
            else "no_go_or_marginal"
        ),
    }
    out_path = artifacts_dir / "vs_title.json"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"Wrote {out_path}")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compare title+content vs title-only on content_manifest test"
    )
    parser.add_argument("--manifest", type=Path, default=CONTENT_MANIFEST_PATH)
    parser.add_argument("--multimodal-model", type=Path, default=None)
    parser.add_argument("--title-model", type=Path, default=TITLE_MODEL_DEFAULT)
    parser.add_argument("--title-dir", type=Path, default=EMBEDDINGS_TITLE_DIR)
    parser.add_argument("--content-emb-dir", type=Path, default=EMBEDDINGS_BODY_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(argv)
    evaluate_vs_title(
        manifest_path=args.manifest,
        multimodal_model_path=args.multimodal_model,
        title_model_path=args.title_model,
        title_dir=args.title_dir,
        content_emb_dir=args.content_emb_dir,
        artifacts_dir=args.artifacts_dir,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
