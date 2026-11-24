#!/usr/bin/env python3
"""Export title+content 11-way MLP to a sklearn-free numpy bundle for ocha_ai_helper."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rw_content_classifier.config import (  # noqa: E402
    ARTIFACTS_DIR,
    CONTENT_MANIFEST_PATH,
    CONTENT_VIEW,
    EMBEDDINGS_BODY_DIR,
    EMBEDDINGS_TITLE_DIR,
    SOURCE_HASH_DIM,
)
from rw_content_classifier.dataset import load_content_manifest  # noqa: E402
from rw_content_classifier.embed import load_split_embeddings  # noqa: E402
from rw_content_classifier.text_utils import WORD_BUCKET_ORDER  # noqa: E402
from rw_content_classifier.train import (  # noqa: E402
    _align_embeddings,
    _meta_lookup,
    build_side_matrix,
)
from rw_title_classifier.side_features_infer import (  # noqa: E402
    PAGE_BIN_ORDER,
    mlp_forward,
    save_infer_bundle,
    softmax,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=ARTIFACTS_DIR / "model.joblib",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_ROOT / "artifacts" / "infer" / "content",
        help="Directory for model.npz + meta.json",
    )
    parser.add_argument(
        "--copy-to",
        type=Path,
        default=None,
        help="Optional second directory to copy the bundle into",
    )
    parser.add_argument("--parity-rows", type=int, default=64)
    parser.add_argument("--atol", type=float, default=1e-5)
    args = parser.parse_args(argv)

    if not args.model.exists():
        raise SystemExit(f"Model not found: {args.model}")

    bundle = joblib.load(args.model)
    clf = bundle["model"]
    class_names = list(bundle.get("class_names") or [])
    source_hash_dim = int(bundle.get("source_hash_dim") or SOURCE_HASH_DIM)
    content_view = str(bundle.get("content_view") or CONTENT_VIEW)
    fusion = str(bundle.get("fusion") or "title_emb||content_emb||side")

    out_dir = save_infer_bundle(
        args.out_dir,
        class_names=class_names,
        coefs=list(clf.coefs_),
        intercepts=list(clf.intercepts_),
        source_hash_dim=source_hash_dim,
        page_bins=list(PAGE_BIN_ORDER),
        out_activation=str(clf.out_activation_),
        meta_extra={
            "source_joblib": str(args.model),
            "encoder": bundle.get("encoder"),
            "content_view": content_view,
            "fusion": fusion,
            "word_buckets": list(WORD_BUCKET_ORDER),
            "concat_order": [
                "title_embedding",
                "content_embedding",
                "has_file",
                "page_bin_onehot",
                "source_id_hash",
                "word_bucket_onehot",
            ],
            "title_mode": "title||content||side",
        },
    )
    npz_path = out_dir / "model.npz"
    meta_json = out_dir / "meta.json"

    # Parity: sklearn vs pure numpy on content_manifest test rows
    manifest = load_content_manifest(CONTENT_MANIFEST_PATH)
    meta_by_id = _meta_lookup(manifest)
    test_ids = (
        manifest.loc[manifest["split"] == "test", "report_id"].astype(int).to_numpy()
    )
    t_ids, t_emb = load_split_embeddings("test", EMBEDDINGS_TITLE_DIR)
    c_ids, c_emb = load_split_embeddings("test", EMBEDDINGS_BODY_DIR)
    n = min(args.parity_rows, len(test_ids))
    ids = test_ids[:n]
    title_rows, content_rows = _align_embeddings(ids, t_ids, t_emb, c_ids, c_emb)
    side = build_side_matrix(ids, meta_by_id)
    x = np.concatenate([title_rows, content_rows, side], axis=1)

    sk_proba = clf.predict_proba(x)
    data = np.load(npz_path)
    n_layers = int(json.loads(meta_json.read_text())["n_layers"])
    coefs = [data[f"coef_{i}"] for i in range(n_layers)]
    intercepts = [data[f"intercept_{i}"] for i in range(n_layers)]
    logits = mlp_forward(x.astype(np.float32), coefs, intercepts)
    np_proba = softmax(logits)
    if not np.allclose(sk_proba, np_proba, atol=args.atol):
        raise SystemExit(
            f"MLP proba parity failed: max abs diff="
            f"{np.max(np.abs(sk_proba - np_proba))}"
        )
    print(f"Parity OK on {n} rows (atol={args.atol})")
    print(f"Wrote {npz_path} and {meta_json}")

    if args.copy_to is not None:
        dest = Path(args.copy_to)
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(npz_path, dest / "model.npz")
        shutil.copy2(meta_json, dest / "meta.json")
        print(f"Copied bundle → {dest}")


if __name__ == "__main__":
    main()
