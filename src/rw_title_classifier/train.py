"""Train a classifier head on cached Model2Vec embeddings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier

from rw_title_classifier.config import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_C_GRID,
    DEFAULT_HEAD,
    DEFAULT_TITLE_MODE,
    LABELS_PATH,
    LR_MAX_ITER,
    MANIFEST_PATH,
    METRICS_DIR,
    MODEL_PATH,
    MLP_ALPHA,
    MLP_HIDDEN_LAYERS,
    MLP_MAX_ITER,
    MLP_SEED,
    TITLE_MODE_ENHANCED,
    TITLE_MODE_PLAIN,
)
from rw_title_classifier.dataset_build import load_manifest
from rw_title_classifier.embed import embeddings_dir_for_mode, load_split_embeddings


def _labels_for_ids(manifest: pd.DataFrame, ids: np.ndarray) -> np.ndarray:
    lookup = {
        int(r.report_id): CLASS_TO_IDX[str(r.label)]
        for r in manifest.itertuples(index=False)
    }
    return np.asarray([lookup[int(i)] for i in ids], dtype=np.int64)


def _train_lr(
    train_x: np.ndarray,
    y_train: np.ndarray,
    val_x: np.ndarray,
    y_val: np.ndarray,
    c_grid: tuple[float, ...],
) -> tuple[object, dict]:
    best_c = c_grid[0]
    best_f1 = -1.0
    best_model: LogisticRegression | None = None
    history: list[dict] = []

    for c in c_grid:
        clf = LogisticRegression(
            C=c,
            class_weight="balanced",
            max_iter=LR_MAX_ITER,
            solver="lbfgs",
            n_jobs=None,
        )
        clf.fit(train_x, y_train)
        pred = clf.predict(val_x)
        macro_f1 = float(f1_score(y_val, pred, average="macro", zero_division=0))
        history.append({"C": c, "val_macro_f1": macro_f1})
        print(f"C={c}: val_macro_f1={macro_f1:.4f}")
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_c = c
            best_model = clf

    assert best_model is not None
    meta = {"head": "lr", "C": best_c, "best_val_macro_f1": best_f1, "history": history}
    return best_model, meta


def _train_mlp(
    train_x: np.ndarray,
    y_train: np.ndarray,
    val_x: np.ndarray,
    y_val: np.ndarray,
    *,
    hidden_layers: tuple[int, ...] = MLP_HIDDEN_LAYERS,
    alpha: float = MLP_ALPHA,
    max_iter: int = MLP_MAX_ITER,
) -> tuple[object, dict]:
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
    print(
        f"Training MLP hidden={hidden_layers} alpha={alpha} "
        f"max_iter={max_iter} …"
    )
    clf.fit(train_x, y_train)
    pred = clf.predict(val_x)
    macro_f1 = float(f1_score(y_val, pred, average="macro", zero_division=0))
    print(f"MLP: val_macro_f1={macro_f1:.4f} (n_iter_={clf.n_iter_})")
    meta = {
        "head": "mlp",
        "hidden_layer_sizes": list(hidden_layers),
        "alpha": alpha,
        "max_iter": max_iter,
        "n_iter": int(clf.n_iter_),
        "best_val_macro_f1": macro_f1,
        "history": [{"val_macro_f1": macro_f1}],
    }
    return clf, meta


def train_model(
    *,
    manifest_path: Path = MANIFEST_PATH,
    head: str = DEFAULT_HEAD,
    title_mode: str = DEFAULT_TITLE_MODE,
    c_grid: tuple[float, ...] = DEFAULT_C_GRID,
    hidden_layers: tuple[int, ...] = MLP_HIDDEN_LAYERS,
    alpha: float = MLP_ALPHA,
    max_iter: int = MLP_MAX_ITER,
) -> dict:
    title_mode = (title_mode or DEFAULT_TITLE_MODE).lower().strip()
    embeddings_dir = embeddings_dir_for_mode(title_mode)
    manifest = load_manifest(manifest_path)
    train_ids, train_x = load_split_embeddings("train", embeddings_dir=embeddings_dir)
    val_ids, val_x = load_split_embeddings("val", embeddings_dir=embeddings_dir)
    y_train = _labels_for_ids(manifest, train_ids)
    y_val = _labels_for_ids(manifest, val_ids)

    head = head.lower().strip()
    if head == "mlp":
        best_model, meta = _train_mlp(
            train_x,
            y_train,
            val_x,
            y_val,
            hidden_layers=hidden_layers,
            alpha=alpha,
            max_iter=max_iter,
        )
    elif head == "lr":
        best_model, meta = _train_lr(train_x, y_train, val_x, y_val, c_grid)
    else:
        raise ValueError(f"Unknown head={head!r}; use 'mlp' or 'lr'")

    meta = {**meta, "title_mode": title_mode}
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": best_model,
        "class_names": list(CLASS_NAMES),
        **{k: v for k, v in meta.items() if k != "history"},
    }
    joblib.dump(bundle, MODEL_PATH)
    LABELS_PATH.write_text(json.dumps(list(CLASS_NAMES), indent=2))
    summary = {
        **meta,
        "train_size": int(len(y_train)),
        "val_size": int(len(y_val)),
        "embeddings_dir": str(embeddings_dir),
    }
    (METRICS_DIR / "train_history.json").write_text(json.dumps(summary, indent=2))
    print(
        f"Saved model → {MODEL_PATH} "
        f"(head={meta['head']}, title_mode={title_mode}, "
        f"val_macro_f1={meta['best_val_macro_f1']:.4f})"
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train title format classifier")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument(
        "--head",
        choices=("mlp", "lr"),
        default=DEFAULT_HEAD,
        help="Classifier head on frozen embeddings (default: mlp)",
    )
    parser.add_argument(
        "--c-grid",
        type=float,
        nargs="+",
        default=list(DEFAULT_C_GRID),
        help="LR only: inverse regularization strengths to try on val",
    )
    parser.add_argument(
        "--hidden",
        type=int,
        nargs="+",
        default=list(MLP_HIDDEN_LAYERS),
        help="MLP only: hidden layer sizes",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=MLP_ALPHA,
        help="MLP only: L2 penalty",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=MLP_MAX_ITER,
        help="MLP only: max training iterations",
    )
    parser.add_argument(
        "--enhanced",
        action="store_true",
        help="Train on enhanced-title embeddings (data/embeddings/enhanced/)",
    )
    parser.add_argument(
        "--title-mode",
        choices=(TITLE_MODE_PLAIN, TITLE_MODE_ENHANCED),
        default=None,
        help="plain (default) or enhanced; --enhanced is a shortcut",
    )
    args = parser.parse_args(argv)
    title_mode = args.title_mode or (
        TITLE_MODE_ENHANCED if args.enhanced else DEFAULT_TITLE_MODE
    )
    train_model(
        manifest_path=args.manifest,
        head=args.head,
        title_mode=title_mode,
        c_grid=tuple(args.c_grid),
        hidden_layers=tuple(args.hidden),
        alpha=args.alpha,
        max_iter=args.max_iter,
    )


if __name__ == "__main__":
    main()
