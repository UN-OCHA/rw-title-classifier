#!/usr/bin/env python3
"""Export side-features MLP to a sklearn-free numpy bundle for ocha_ai_helper."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rw_title_classifier.config import (  # noqa: E402
    ARTIFACTS_DIR,
    EMBEDDINGS_DIR,
    MANIFEST_PATH,
)
from rw_title_classifier.dataset_build import load_manifest  # noqa: E402
from rw_title_classifier.embed import load_split_embeddings  # noqa: E402
from rw_title_classifier.side_features import (  # noqa: E402
    PAGE_BIN_ORDER,
    _labels_for_ids,
    _meta_lookup,
    build_side_matrix,
    filter_split_by_ids,
    report_ids_since,
    resolve_min_created,
)
from rw_title_classifier.side_features_infer import (  # noqa: E402
    load_infer_bundle,
    save_infer_bundle,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=ARTIFACTS_DIR / "model_side_features_last10y.joblib",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ARTIFACTS_DIR / "infer" / "title",
        help="Directory for model.npz + meta.json",
    )
    parser.add_argument(
        "--copy-to",
        type=Path,
        default=None,
        help="Optional second directory to copy the bundle into (e.g. ocha_ai_helper/html/models/title)",
    )
    parser.add_argument("--last-years", type=int, default=10)
    parser.add_argument("--parity-rows", type=int, default=64)
    parser.add_argument("--atol", type=float, default=1e-5)
    args = parser.parse_args(argv)

    if not args.model.exists():
        raise SystemExit(f"Model not found: {args.model}")

    bundle = joblib.load(args.model)
    clf = bundle["model"]
    class_names = list(bundle.get("class_names") or [])
    source_hash_dim = int(bundle.get("source_hash_dim") or 16)
    page_bins = list(
        (bundle.get("feature_schema") or {}).get("page_bins") or PAGE_BIN_ORDER
    )

    out_dir = save_infer_bundle(
        args.out_dir,
        class_names=class_names,
        coefs=list(clf.coefs_),
        intercepts=list(clf.intercepts_),
        source_hash_dim=source_hash_dim,
        page_bins=page_bins,
        out_activation=str(clf.out_activation_),
        meta_extra={
            "source_joblib": str(args.model),
            "encoder": bundle.get("encoder"),
            "date_filter": bundle.get("date_filter"),
        },
    )
    npz_path = out_dir / "model.npz"
    meta_json = out_dir / "meta.json"

    # Parity: sklearn vs pure numpy on recent test rows
    manifest = load_manifest(MANIFEST_PATH)
    meta_by_id = _meta_lookup(manifest)
    keep = report_ids_since(
        manifest, resolve_min_created(last_years=args.last_years)
    )
    test_ids, test_emb = load_split_embeddings("test", embeddings_dir=EMBEDDINGS_DIR)
    test_ids, test_emb = filter_split_by_ids(test_ids, test_emb, keep)
    n = min(args.parity_rows, len(test_ids))
    ids = test_ids[:n]
    emb = test_emb[:n]
    side = build_side_matrix(ids, meta_by_id, bundle["source_hasher"])
    x = np.concatenate([emb, side], axis=1)

    sk_proba = clf.predict_proba(x)
    infer = load_infer_bundle(out_dir)

    def _pagecount(meta: dict) -> int | None:
        raw = meta.get("file_pagecount")
        text = str(raw).strip() if raw is not None else ""
        if not text or text.lower() in ("nan", "none"):
            return None
        try:
            return int(float(text))
        except ValueError:
            return None

    pure_side = np.stack(
        [
            infer.side_features(
                has_file=bool(meta_by_id[int(rid)]["has_file"]),
                pagecount=_pagecount(meta_by_id[int(rid)]),
                source_id=meta_by_id[int(rid)].get("source_id"),
            )
            for rid in ids.tolist()
        ]
    )
    if not np.allclose(side, pure_side, atol=args.atol):
        raise SystemExit(
            f"Side-feature parity failed: max abs diff="
            f"{np.max(np.abs(side - pure_side))}"
        )
    x_pure = np.concatenate([emb, pure_side], axis=1)
    np_proba = infer.predict_proba_from_features(x_pure)
    if not np.allclose(sk_proba, np_proba, atol=args.atol):
        raise SystemExit(
            f"MLP proba parity failed: max abs diff="
            f"{np.max(np.abs(sk_proba - np_proba))}"
        )
    print(f"Parity OK on {n} rows (atol={args.atol})")
    print(f"Wrote {npz_path} and {meta_json}")

    if args.copy_to is not None:
        dest = args.copy_to
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "model.npz").write_bytes(npz_path.read_bytes())
        (dest / "meta.json").write_text(meta_json.read_text())
        print(f"Copied bundle → {dest}")


if __name__ == "__main__":
    main()
