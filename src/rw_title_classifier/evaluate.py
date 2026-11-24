"""Evaluate the trained classifier on the test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from rw_title_classifier.config import (
    CLASS_NAMES,
    DEFAULT_TITLE_MODE,
    MANIFEST_PATH,
    METRICS_DIR,
    MODEL_PATH,
    TITLE_MODE_ENHANCED,
    TITLE_MODE_PLAIN,
)
from rw_title_classifier.dataset_build import load_manifest
from rw_title_classifier.embed import embeddings_dir_for_mode, load_split_embeddings
from rw_title_classifier.train import _labels_for_ids


def evaluate(
    *,
    model_path: Path = MODEL_PATH,
    manifest_path: Path = MANIFEST_PATH,
    title_mode: str | None = None,
) -> dict:
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    bundle = joblib.load(model_path)
    model = bundle["model"]
    class_names = list(bundle.get("class_names") or CLASS_NAMES)
    mode = (title_mode or bundle.get("title_mode") or DEFAULT_TITLE_MODE).lower().strip()
    embeddings_dir = embeddings_dir_for_mode(mode)

    manifest = load_manifest(manifest_path)
    test_ids, test_x = load_split_embeddings("test", embeddings_dir=embeddings_dir)
    y_true = _labels_for_ids(manifest, test_ids)
    y_pred = model.predict(test_x)

    per_class = f1_score(
        y_true,
        y_pred,
        average=None,
        labels=list(range(len(class_names))),
        zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "per_class_f1": {
            name: float(score) for name, score in zip(class_names, per_class)
        },
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(len(class_names)))
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=class_names,
            digits=4,
            zero_division=0,
        ),
        "test_size": int(len(y_true)),
        "C": bundle.get("C"),
        "title_mode": mode,
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = METRICS_DIR / "test_metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2))
    print(metrics["classification_report"])
    print("macro_f1:", metrics["macro_f1"])
    print("accuracy:", metrics["accuracy"])
    print(f"Wrote {out_path}")
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate title format classifier")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument(
        "--enhanced",
        action="store_true",
        help="Evaluate against enhanced-title embeddings",
    )
    parser.add_argument(
        "--title-mode",
        choices=(TITLE_MODE_PLAIN, TITLE_MODE_ENHANCED),
        default=None,
        help="Override title mode (default: read from model bundle)",
    )
    args = parser.parse_args(argv)
    title_mode = args.title_mode or (TITLE_MODE_ENHANCED if args.enhanced else None)
    evaluate(
        model_path=args.model,
        manifest_path=args.manifest,
        title_mode=title_mode,
    )


if __name__ == "__main__":
    main()
