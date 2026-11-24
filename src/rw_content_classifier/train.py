"""Train 11-way MLP on title+content+side features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.neural_network import MLPClassifier

from rw_content_classifier.config import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    CLASS_TO_IDX,
    CONTENT_MANIFEST_PATH,
    CONTENT_VIEW,
    EMBEDDINGS_BODY_DIR,
    EMBEDDINGS_TITLE_DIR,
    MLP_ALPHA,
    MLP_HIDDEN_LAYERS,
    MLP_MAX_ITER,
    MLP_SEED,
    MODEL2VEC_NAME,
    SOURCE_HASH_DIM,
)
from rw_content_classifier.dataset import load_content_manifest
from rw_content_classifier.embed import load_split_embeddings
from rw_content_classifier.side_features import as_optional_int, build_multimodal_side


def _labels_for_ids(manifest: pd.DataFrame, ids: np.ndarray) -> np.ndarray:
    by_id = {
        int(r.report_id): int(CLASS_TO_IDX[str(r.format_name)])
        for r in manifest.itertuples(index=False)
        if str(r.format_name) in CLASS_TO_IDX
    }
    return np.asarray([by_id[int(rid)] for rid in ids.tolist()], dtype=np.int64)


def _meta_lookup(manifest: pd.DataFrame) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for row in manifest.itertuples(index=False):
        has_file = row.has_file
        if not isinstance(has_file, bool):
            has_file = str(has_file).strip().lower() in ("1", "true", "yes")
        out[int(row.report_id)] = {
            "has_file": bool(has_file),
            "file_pagecount": getattr(row, "file_pagecount", None),
            "source_id": getattr(row, "source_id", "") or "",
            "word_count": int(getattr(row, "word_count", 0) or 0),
        }
    return out


def build_side_matrix(ids: np.ndarray, meta_by_id: dict[int, dict]) -> np.ndarray:
    rows = []
    for rid in ids.tolist():
        meta = meta_by_id.get(int(rid), {})
        rows.append(
            build_multimodal_side(
                has_file=bool(meta.get("has_file")),
                pagecount=as_optional_int(meta.get("file_pagecount")),
                source_id=meta.get("source_id"),
                word_count=int(meta.get("word_count") or 0),
                source_hash_dim=SOURCE_HASH_DIM,
            )
        )
    return np.stack(rows).astype(np.float32)


def _align_embeddings(
    ids: np.ndarray,
    title_ids: np.ndarray,
    title_emb: np.ndarray,
    content_ids: np.ndarray,
    content_emb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    t_map = {int(i): j for j, i in enumerate(title_ids.tolist())}
    c_map = {int(i): j for j, i in enumerate(content_ids.tolist())}
    t_rows = []
    c_rows = []
    for rid in ids.tolist():
        rid = int(rid)
        if rid not in t_map or rid not in c_map:
            raise KeyError(f"Missing embedding for report_id={rid}")
        t_rows.append(title_emb[t_map[rid]])
        c_rows.append(content_emb[c_map[rid]])
    return np.stack(t_rows), np.stack(c_rows)


def train_and_evaluate(
    *,
    manifest_path: Path = CONTENT_MANIFEST_PATH,
    title_dir: Path = EMBEDDINGS_TITLE_DIR,
    content_emb_dir: Path = EMBEDDINGS_BODY_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    hidden_layers: tuple[int, ...] = MLP_HIDDEN_LAYERS,
    alpha: float = MLP_ALPHA,
    max_iter: int = MLP_MAX_ITER,
) -> dict:
    manifest = load_content_manifest(manifest_path)
    meta_by_id = _meta_lookup(manifest)

    train_ids = manifest.loc[manifest["split"] == "train", "report_id"].astype(int).to_numpy()
    val_ids = manifest.loc[manifest["split"] == "val", "report_id"].astype(int).to_numpy()
    test_ids = manifest.loc[manifest["split"] == "test", "report_id"].astype(int).to_numpy()

    t_tr_ids, t_tr = load_split_embeddings("train", title_dir)
    t_va_ids, t_va = load_split_embeddings("val", title_dir)
    t_te_ids, t_te = load_split_embeddings("test", title_dir)
    c_tr_ids, c_tr = load_split_embeddings("train", content_emb_dir)
    c_va_ids, c_va = load_split_embeddings("val", content_emb_dir)
    c_te_ids, c_te = load_split_embeddings("test", content_emb_dir)

    tr_t, tr_c = _align_embeddings(train_ids, t_tr_ids, t_tr, c_tr_ids, c_tr)
    va_t, va_c = _align_embeddings(val_ids, t_va_ids, t_va, c_va_ids, c_va)
    te_t, te_c = _align_embeddings(test_ids, t_te_ids, t_te, c_te_ids, c_te)

    y_train = _labels_for_ids(manifest, train_ids)
    y_val = _labels_for_ids(manifest, val_ids)
    y_test = _labels_for_ids(manifest, test_ids)

    side_tr = build_side_matrix(train_ids, meta_by_id)
    side_va = build_side_matrix(val_ids, meta_by_id)
    side_te = build_side_matrix(test_ids, meta_by_id)

    x_train = np.concatenate([tr_t, tr_c, side_tr], axis=1)
    x_val = np.concatenate([va_t, va_c, side_va], axis=1)
    x_test = np.concatenate([te_t, te_c, side_te], axis=1)
    print(
        f"Features: title={tr_t.shape[1]} content={tr_c.shape[1]} "
        f"side={side_tr.shape[1]} → {x_train.shape[1]} (n_train={len(train_ids)})"
    )

    clf = MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        activation="relu",
        alpha=alpha,
        max_iter=max_iter,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=MLP_SEED,
    )
    print(f"Training MLP hidden={hidden_layers} …")
    clf.fit(x_train, y_train)
    val_f1 = float(
        f1_score(y_val, clf.predict(x_val), average="macro", zero_division=0)
    )
    print(f"val_macro_f1={val_f1:.4f} (n_iter_={clf.n_iter_})")

    test_pred = clf.predict(x_test)
    report = classification_report(
        y_test,
        test_pred,
        target_names=list(CLASS_NAMES),
        digits=4,
        zero_division=0,
    )
    per_class = f1_score(
        y_test,
        test_pred,
        average=None,
        labels=list(range(len(CLASS_NAMES))),
        zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(y_test, test_pred)),
        "macro_f1": float(
            f1_score(y_test, test_pred, average="macro", zero_division=0)
        ),
        "val_macro_f1": val_f1,
        "per_class_f1": {
            name: float(s) for name, s in zip(CLASS_NAMES, per_class)
        },
        "confusion_matrix": confusion_matrix(
            y_test, test_pred, labels=list(range(len(CLASS_NAMES)))
        ).tolist(),
        "n_train": int(len(train_ids)),
        "n_val": int(len(val_ids)),
        "n_test": int(len(test_ids)),
        "content_view": CONTENT_VIEW,
        "encoder": MODEL2VEC_NAME,
        "fusion": "title_emb||content_emb||side",
        "class_names": list(CLASS_NAMES),
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifacts_dir / "model.joblib"
    metrics_path = artifacts_dir / "metrics.json"
    bundle = {
        "model": clf,
        "class_names": list(CLASS_NAMES),
        "content_view": CONTENT_VIEW,
        "source_hash_dim": SOURCE_HASH_DIM,
        "encoder": MODEL2VEC_NAME,
        "fusion": "title_emb||content_emb||side",
        "val_macro_f1": val_f1,
        "test_macro_f1": metrics["macro_f1"],
    }
    joblib.dump(bundle, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(report)
    print(f"macro_f1={metrics['macro_f1']:.4f} acc={metrics['accuracy']:.4f}")
    print(f"Saved {model_path}")
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train 11-way title+content+side MLP"
    )
    parser.add_argument("--manifest", type=Path, default=CONTENT_MANIFEST_PATH)
    parser.add_argument("--title-dir", type=Path, default=EMBEDDINGS_TITLE_DIR)
    parser.add_argument("--content-emb-dir", type=Path, default=EMBEDDINGS_BODY_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--hidden", type=int, nargs="+", default=list(MLP_HIDDEN_LAYERS))
    parser.add_argument("--alpha", type=float, default=MLP_ALPHA)
    parser.add_argument("--max-iter", type=int, default=MLP_MAX_ITER)
    args = parser.parse_args(argv)
    train_and_evaluate(
        manifest_path=args.manifest,
        title_dir=args.title_dir,
        content_emb_dir=args.content_emb_dir,
        artifacts_dir=args.artifacts_dir,
        hidden_layers=tuple(args.hidden),
        alpha=args.alpha,
        max_iter=args.max_iter,
    )


if __name__ == "__main__":
    main()
