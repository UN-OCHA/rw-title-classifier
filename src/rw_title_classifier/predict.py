"""Predict content format from a report title."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from rw_title_classifier.config import (
    CLASS_NAMES,
    DEFAULT_TITLE_MODE,
    MODEL2VEC_NAME,
    MODEL_PATH,
    TITLE_MODE_ENHANCED,
)
from rw_title_classifier.embed import load_encoder
from rw_title_classifier.title_enhance import enhance_title


def load_bundle(model_path: Path = MODEL_PATH) -> dict:
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    return joblib.load(model_path)


def predict_title(
    title: str,
    *,
    model_path: Path = MODEL_PATH,
    encoder_name: str = MODEL2VEC_NAME,
    encoder=None,
    has_file: bool = False,
    file_pagecount: int | None = None,
    source_shortnames: str = "",
) -> dict:
    title = (title or "").strip()
    if not title:
        raise ValueError("Empty title")

    bundle = load_bundle(model_path)
    model = bundle["model"]
    class_names = list(bundle.get("class_names") or CLASS_NAMES)
    title_mode = (bundle.get("title_mode") or DEFAULT_TITLE_MODE).lower().strip()
    if title_mode == TITLE_MODE_ENHANCED:
        text = enhance_title(
            title,
            has_file=has_file,
            file_pagecount=file_pagecount,
            source_shortnames=source_shortnames,
        )
    else:
        text = title

    if encoder is None:
        encoder = load_encoder(encoder_name)

    emb = np.asarray(encoder.encode([text], max_length=None), dtype=np.float32)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(emb)[0]
    else:
        # Fallback: one-hot from predict
        pred = int(model.predict(emb)[0])
        probs = np.zeros(len(class_names), dtype=np.float64)
        probs[pred] = 1.0
    idx = int(np.argmax(probs))
    return {
        "label": class_names[idx],
        "title_mode": title_mode,
        "input_text": text,
        "probabilities": {
            name: float(prob) for name, prob in zip(class_names, probs)
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Predict format from a title")
    parser.add_argument("title", type=str, help="Report title text")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--encoder", default=MODEL2VEC_NAME)
    parser.add_argument(
        "--has-file",
        action="store_true",
        help="Report has a file attachment (enhanced models)",
    )
    parser.add_argument(
        "--pagecount",
        type=int,
        default=None,
        help="Attachment page count (enhanced models)",
    )
    parser.add_argument(
        "--sources",
        type=str,
        default="",
        help="Source shortname at create time (enhanced models; only the first is used if pipe-separated)",
    )
    args = parser.parse_args(argv)
    result = predict_title(
        args.title,
        model_path=args.model,
        encoder_name=args.encoder,
        has_file=args.has_file,
        file_pagecount=args.pagecount,
        source_shortnames=args.sources,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
