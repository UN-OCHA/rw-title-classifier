#!/usr/bin/env python3
"""Score current last10y title MLP on intake classified test (classify→final)."""

from __future__ import annotations

import argparse
import json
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
    CLASS_NAMES,
    EMBEDDINGS_INTAKE_DIR,
    INTAKE_MANIFEST_PATH,
    METRICS_DIR,
    MODEL2VEC_NAME,
)
from rw_title_classifier.dataset_build import load_manifest  # noqa: E402
from rw_title_classifier.embed import load_encoder, load_split_embeddings  # noqa: E402
from rw_title_classifier.side_features import (  # noqa: E402
    _labels_for_ids,
    _meta_lookup,
    build_side_matrix,
    metrics_for_predictions,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=INTAKE_MANIFEST_PATH)
    parser.add_argument("--embeddings-dir", type=Path, default=EMBEDDINGS_INTAKE_DIR)
    parser.add_argument(
        "--model",
        type=Path,
        default=ARTIFACTS_DIR / "model_side_features_last10y.joblib",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=METRICS_DIR / "intake_baseline_classified_test.json",
    )
    parser.add_argument(
        "--stratum",
        type=str,
        default="classified",
        help="Restrict test eval to this stratum (default classified)",
    )
    args = parser.parse_args(argv)

    if not args.model.exists():
        raise SystemExit(f"Model not found: {args.model}")
    if not args.manifest.exists():
        raise SystemExit(f"Manifest not found: {args.manifest}")

    manifest = load_manifest(args.manifest)
    test_ids, test_emb = load_split_embeddings("test", embeddings_dir=args.embeddings_dir)
    if "stratum" in manifest.columns and args.stratum:
        keep = set(
            manifest.loc[manifest["stratum"] == args.stratum, "report_id"]
            .astype(int)
            .tolist()
        )
        mask = np.asarray([int(i) in keep for i in test_ids.tolist()], dtype=bool)
        test_ids, test_emb = test_ids[mask], test_emb[mask]
        print(f"Restricted to stratum={args.stratum}: n={len(test_ids)}")

    if len(test_ids) == 0:
        raise SystemExit("No test rows after stratum filter")

    bundle = joblib.load(args.model)
    clf = bundle["model"]
    source_hasher = bundle["source_hasher"]
    meta_by_id = _meta_lookup(manifest)
    y_true = _labels_for_ids(manifest, test_ids)
    side = build_side_matrix(test_ids, meta_by_id, source_hasher)
    x = np.concatenate([test_emb, side], axis=1)
    y_pred = clf.predict(x)
    metrics = metrics_for_predictions(y_true, y_pred)
    metrics.update(
        {
            "model": str(args.model),
            "manifest": str(args.manifest),
            "embeddings_dir": str(args.embeddings_dir),
            "stratum": args.stratum,
            "encoder": bundle.get("encoder") or MODEL2VEC_NAME,
            "class_names": list(CLASS_NAMES),
        }
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2))
    print(
        f"baseline stratum={args.stratum}: "
        f"acc={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} "
        f"weighted_f1={metrics['weighted_f1']:.4f} n={metrics['n']}"
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
