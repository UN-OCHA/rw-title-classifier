#!/usr/bin/env python3
"""Compare intake-trained MLP vs last10y baseline on intake test slices."""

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
    MODEL_SIDE_FEATURES_INTAKE_PATH,
)
from rw_title_classifier.dataset_build import load_manifest  # noqa: E402
from rw_title_classifier.embed import load_split_embeddings  # noqa: E402
from rw_title_classifier.side_features import (  # noqa: E402
    _labels_for_ids,
    _meta_lookup,
    _stratum_for_ids,
    build_side_matrix,
    metrics_for_predictions,
)


def _score_model(
    model_path: Path,
    *,
    manifest,
    test_ids: np.ndarray,
    test_emb: np.ndarray,
) -> dict:
    bundle = joblib.load(model_path)
    clf = bundle["model"]
    source_hasher = bundle["source_hasher"]
    meta_by_id = _meta_lookup(manifest)
    y_true = _labels_for_ids(manifest, test_ids)
    side = build_side_matrix(test_ids, meta_by_id, source_hasher)
    x = np.concatenate([test_emb, side], axis=1)
    y_pred = clf.predict(x)
    strata = _stratum_for_ids(manifest, test_ids)
    metrics = metrics_for_predictions(y_true, y_pred, ids=test_ids, strata=strata)
    metrics["model"] = str(model_path)
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=INTAKE_MANIFEST_PATH)
    parser.add_argument("--embeddings-dir", type=Path, default=EMBEDDINGS_INTAKE_DIR)
    parser.add_argument(
        "--baseline-model",
        type=Path,
        default=ARTIFACTS_DIR / "model_side_features_last10y.joblib",
    )
    parser.add_argument(
        "--intake-model",
        type=Path,
        default=MODEL_SIDE_FEATURES_INTAKE_PATH,
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=METRICS_DIR / "intake_vs_baseline.json",
    )
    args = parser.parse_args(argv)

    for path in (args.manifest, args.baseline_model, args.intake_model):
        if not path.exists():
            raise SystemExit(f"Missing: {path}")

    manifest = load_manifest(args.manifest)
    test_ids, test_emb = load_split_embeddings("test", embeddings_dir=args.embeddings_dir)

    baseline = _score_model(
        args.baseline_model,
        manifest=manifest,
        test_ids=test_ids,
        test_emb=test_emb,
    )
    intake = _score_model(
        args.intake_model,
        manifest=manifest,
        test_ids=test_ids,
        test_emb=test_emb,
    )

    # Classified-only KPI
    keep = set(
        manifest.loc[manifest["stratum"] == "classified", "report_id"].astype(int).tolist()
    )
    mask = np.asarray([int(i) in keep for i in test_ids.tolist()], dtype=bool)
    c_ids, c_emb = test_ids[mask], test_emb[mask]
    baseline_c = _score_model(
        args.baseline_model, manifest=manifest, test_ids=c_ids, test_emb=c_emb
    )
    intake_c = _score_model(
        args.intake_model, manifest=manifest, test_ids=c_ids, test_emb=c_emb
    )

    report = {
        "primary_kpi": "classified_test",
        "classified_test": {
            "baseline": {
                "accuracy": baseline_c["accuracy"],
                "macro_f1": baseline_c["macro_f1"],
                "weighted_f1": baseline_c["weighted_f1"],
                "n": baseline_c["n"],
                "per_class_f1": baseline_c["per_class_f1"],
            },
            "intake": {
                "accuracy": intake_c["accuracy"],
                "macro_f1": intake_c["macro_f1"],
                "weighted_f1": intake_c["weighted_f1"],
                "n": intake_c["n"],
                "per_class_f1": intake_c["per_class_f1"],
            },
            "delta_accuracy": intake_c["accuracy"] - baseline_c["accuracy"],
            "delta_macro_f1": intake_c["macro_f1"] - baseline_c["macro_f1"],
            "improved": (
                intake_c["macro_f1"] > baseline_c["macro_f1"]
                or intake_c["accuracy"] > baseline_c["accuracy"]
            ),
        },
        "full_test": {
            "baseline": {
                "accuracy": baseline["accuracy"],
                "macro_f1": baseline["macro_f1"],
                "weighted_f1": baseline["weighted_f1"],
                "by_stratum": baseline.get("by_stratum"),
                "n": baseline["n"],
            },
            "intake": {
                "accuracy": intake["accuracy"],
                "macro_f1": intake["macro_f1"],
                "weighted_f1": intake["weighted_f1"],
                "by_stratum": intake.get("by_stratum"),
                "n": intake["n"],
            },
        },
        "class_names": list(CLASS_NAMES),
        "confusion_matrix_classified_intake": intake_c["confusion_matrix"],
        "confusion_matrix_classified_baseline": baseline_c["confusion_matrix"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    kpi = report["classified_test"]
    print(
        f"classified test: baseline acc={kpi['baseline']['accuracy']:.4f} "
        f"macro_f1={kpi['baseline']['macro_f1']:.4f} → intake "
        f"acc={kpi['intake']['accuracy']:.4f} macro_f1={kpi['intake']['macro_f1']:.4f} "
        f"(Δacc={kpi['delta_accuracy']:+.4f} Δmacro={kpi['delta_macro_f1']:+.4f}) "
        f"improved={kpi['improved']}"
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
