"""Train / eval / predict: plain Model2Vec embeddings + structured side features.

Side vector (per row):
  has_file (1) ‖ page_bin one-hot (7) ‖ hashed source_id (SIDE_SOURCE_HASH_DIM)

Uses first ``source_id`` from the manifest (create-time aligned). New source IDs
at inference hash into the same fixed-width slots (no vocab retrain required).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction import FeatureHasher
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.neural_network import MLPClassifier

from rw_title_classifier.config import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    CLASS_TO_IDX,
    EMBEDDINGS_DIR,
    MANIFEST_PATH,
    METRICS_DIR,
    MLP_ALPHA,
    MLP_HIDDEN_LAYERS,
    MLP_MAX_ITER,
    MLP_SEED,
    MODEL2VEC_NAME,
    MODEL_SIDE_FEATURES_PATH,
    SIDE_SOURCE_HASH_DIM,
)
from rw_title_classifier.dataset_build import load_manifest
from rw_title_classifier.embed import load_encoder, load_split_embeddings
from rw_title_classifier.title_enhance import (
    PAGE_BIN_1,
    PAGE_BIN_LONG,
    PAGE_BIN_MEDIUM,
    PAGE_BIN_NONE,
    PAGE_BIN_SHORT,
    PAGE_BIN_UNKNOWN,
    PAGE_BIN_VLONG,
    _as_bool_has_file,
    _as_optional_int,
    pagecount_bin,
)

PAGE_BIN_ORDER = (
    PAGE_BIN_NONE,
    PAGE_BIN_UNKNOWN,
    PAGE_BIN_1,
    PAGE_BIN_SHORT,
    PAGE_BIN_MEDIUM,
    PAGE_BIN_LONG,
    PAGE_BIN_VLONG,
)

TRAIN_HISTORY_PATH = METRICS_DIR / "side_features_train_history.json"
TEST_METRICS_PATH = METRICS_DIR / "side_features_test_metrics.json"


def resolve_min_created(
    *,
    last_years: int | None = None,
    min_date: str | None = None,
    now: datetime | None = None,
) -> pd.Timestamp | None:
    """Return UTC cutoff timestamp, or None for no filter."""
    if last_years is not None and min_date:
        raise ValueError("Pass only one of last_years or min_date")
    if last_years is not None:
        if last_years <= 0:
            raise ValueError("last_years must be > 0")
        ref = now or datetime.now(timezone.utc)
        return pd.Timestamp(ref) - pd.DateOffset(years=int(last_years))
    if min_date:
        ts = pd.Timestamp(min_date)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        return ts
    return None


def report_ids_since(
    manifest: pd.DataFrame,
    min_created: pd.Timestamp,
) -> set[int]:
    if "date_created" not in manifest.columns:
        raise SystemExit(
            "Manifest is missing date_created. Backfill with:\n"
            "  python scripts/build_dataset.py --enrich-manifest"
        )
    dates = pd.to_datetime(manifest["date_created"], utc=True, errors="coerce")
    mask = dates >= min_created
    missing = int(dates.isna().sum())
    if missing:
        print(f"Warning: {missing} rows have unparseable date_created (excluded)")
    return set(manifest.loc[mask, "report_id"].astype(int).tolist())


def filter_split_by_ids(
    ids: np.ndarray,
    emb: np.ndarray,
    keep: set[int],
) -> tuple[np.ndarray, np.ndarray]:
    mask = np.asarray([int(i) in keep for i in ids.tolist()], dtype=bool)
    return ids[mask], emb[mask]


def _labels_for_ids(manifest: pd.DataFrame, ids: np.ndarray) -> np.ndarray:
    lookup = {
        int(r.report_id): CLASS_TO_IDX[str(r.label)]
        for r in manifest.itertuples(index=False)
    }
    return np.asarray([lookup[int(i)] for i in ids], dtype=np.int64)


def _normalize_source_id(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    if not text or text.lower() in ("nan", "none", ""):
        return ""
    # Prefer first id if pipe-joined accidentally.
    text = text.split("|", 1)[0].strip()
    try:
        return str(int(float(text)))
    except (TypeError, ValueError):
        return text


def _page_bin_onehot(bin_name: str) -> np.ndarray:
    vec = np.zeros(len(PAGE_BIN_ORDER), dtype=np.float32)
    try:
        vec[PAGE_BIN_ORDER.index(bin_name)] = 1.0
    except ValueError:
        vec[PAGE_BIN_ORDER.index(PAGE_BIN_UNKNOWN)] = 1.0
    return vec


def make_source_hasher(n_features: int = SIDE_SOURCE_HASH_DIM) -> FeatureHasher:
    return FeatureHasher(
        n_features=n_features,
        input_type="dict",
        alternate_sign=False,
    )


def feature_schema(*, source_hash_dim: int = SIDE_SOURCE_HASH_DIM) -> dict:
    return {
        "has_file": True,
        "page_bins": list(PAGE_BIN_ORDER),
        "source_id_hash_dim": source_hash_dim,
        "concat_order": [
            "embedding",
            "has_file",
            "page_bin_onehot",
            "source_id_hash",
        ],
        "title_mode": "plain+side_features",
        "source_key": "source_id",
    }


def build_side_vector(
    *,
    has_file: Any,
    file_pagecount: Any,
    source_id: Any,
    source_hasher: FeatureHasher,
) -> np.ndarray:
    """Return shape (side_dim,) float32 vector."""
    has = _as_bool_has_file(has_file)
    pages = _as_optional_int(file_pagecount)
    bin_name = pagecount_bin(has, pages)
    sid = _normalize_source_id(source_id)
    base = np.concatenate(
        [
            np.asarray([1.0 if has else 0.0], dtype=np.float32),
            _page_bin_onehot(bin_name),
        ]
    )
    hashed = (
        source_hasher.transform([{sid: 1} if sid else {}])
        .toarray()
        .astype(np.float32)[0]
    )
    return np.concatenate([base, hashed]).astype(np.float32)


def build_side_matrix(
    ids: np.ndarray,
    meta_by_id: dict[int, dict],
    source_hasher: FeatureHasher,
) -> np.ndarray:
    rows = [
        build_side_vector(
            has_file=meta_by_id.get(int(rid), {}).get("has_file", 0),
            file_pagecount=meta_by_id.get(int(rid), {}).get("file_pagecount"),
            source_id=meta_by_id.get(int(rid), {}).get("source_id", ""),
            source_hasher=source_hasher,
        )
        for rid in ids.tolist()
    ]
    return np.stack(rows).astype(np.float32)


def _meta_lookup(manifest: pd.DataFrame) -> dict[int, dict]:
    if "source_id" not in manifest.columns:
        raise SystemExit(
            "Manifest is missing source_id. Backfill with:\n"
            "  python scripts/build_dataset.py --enrich-manifest\n"
            "or resample from a refreshed catalog:\n"
            "  python scripts/build_dataset.py --sample-only"
        )
    out: dict[int, dict] = {}
    for row in manifest.itertuples(index=False):
        out[int(row.report_id)] = {
            "has_file": getattr(row, "has_file", 0),
            "file_pagecount": getattr(row, "file_pagecount", ""),
            "source_id": getattr(row, "source_id", ""),
        }
    nonempty = sum(1 for v in out.values() if _normalize_source_id(v["source_id"]))
    if nonempty == 0:
        print(
            "Warning: all source_id values are empty. "
            "Run: python scripts/build_dataset.py --enrich-manifest"
        )
    else:
        print(f"source_id present for {nonempty}/{len(out)} reports")
    return out


def _weights_for_ids(manifest: pd.DataFrame, ids: np.ndarray) -> np.ndarray | None:
    """Return sample_weight vector if manifest has sample_weight column."""
    if "sample_weight" not in manifest.columns:
        return None
    lookup = {
        int(r.report_id): float(getattr(r, "sample_weight", 1.0) or 1.0)
        for r in manifest.itertuples(index=False)
    }
    return np.asarray([lookup[int(i)] for i in ids.tolist()], dtype=np.float64)


def _stratum_for_ids(manifest: pd.DataFrame, ids: np.ndarray) -> list[str]:
    if "stratum" not in manifest.columns:
        return ["unknown"] * len(ids)
    lookup = {
        int(r.report_id): str(getattr(r, "stratum", "unknown") or "unknown")
        for r in manifest.itertuples(index=False)
    }
    return [lookup[int(i)] for i in ids.tolist()]


def metrics_for_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    ids: np.ndarray | None = None,
    strata: list[str] | None = None,
) -> dict:
    per_class = f1_score(
        y_true,
        y_pred,
        average=None,
        labels=list(range(len(CLASS_NAMES))),
        zero_division=0,
    )
    out: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "per_class_f1": {
            name: float(score) for name, score in zip(CLASS_NAMES, per_class)
        },
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(len(CLASS_NAMES)))
        ).tolist(),
        "n": int(len(y_true)),
    }
    if strata is not None and ids is not None:
        by_stratum: dict[str, dict] = {}
        for name in sorted(set(strata)):
            mask = np.asarray([s == name for s in strata], dtype=bool)
            if not mask.any():
                continue
            by_stratum[name] = {
                "accuracy": float(accuracy_score(y_true[mask], y_pred[mask])),
                "macro_f1": float(
                    f1_score(
                        y_true[mask],
                        y_pred[mask],
                        average="macro",
                        zero_division=0,
                    )
                ),
                "weighted_f1": float(
                    f1_score(
                        y_true[mask],
                        y_pred[mask],
                        average="weighted",
                        zero_division=0,
                    )
                ),
                "n": int(mask.sum()),
            }
        out["by_stratum"] = by_stratum
    return out


def train_and_evaluate(
    *,
    manifest_path: Path = MANIFEST_PATH,
    embeddings_dir: Path = EMBEDDINGS_DIR,
    model_path: Path = MODEL_SIDE_FEATURES_PATH,
    source_hash_dim: int = SIDE_SOURCE_HASH_DIM,
    hidden_layers: tuple[int, ...] = MLP_HIDDEN_LAYERS,
    alpha: float = MLP_ALPHA,
    max_iter: int = MLP_MAX_ITER,
    last_years: int | None = None,
    min_date: str | None = None,
    metrics_suffix: str = "",
    use_sample_weight: bool = True,
) -> dict:
    manifest = load_manifest(manifest_path)
    meta_by_id = _meta_lookup(manifest)
    source_hasher = make_source_hasher(source_hash_dim)

    min_created = resolve_min_created(last_years=last_years, min_date=min_date)
    keep_ids: set[int] | None = None
    if min_created is not None:
        keep_ids = report_ids_since(manifest, min_created)
        print(
            f"Date filter: date_created >= {min_created.isoformat()} "
            f"→ {len(keep_ids)}/{len(manifest)} reports"
        )

    train_ids, train_emb = load_split_embeddings("train", embeddings_dir=embeddings_dir)
    val_ids, val_emb = load_split_embeddings("val", embeddings_dir=embeddings_dir)
    test_ids, test_emb = load_split_embeddings("test", embeddings_dir=embeddings_dir)

    if keep_ids is not None:
        before = (len(train_ids), len(val_ids), len(test_ids))
        train_ids, train_emb = filter_split_by_ids(train_ids, train_emb, keep_ids)
        val_ids, val_emb = filter_split_by_ids(val_ids, val_emb, keep_ids)
        test_ids, test_emb = filter_split_by_ids(test_ids, test_emb, keep_ids)
        print(
            f"Split sizes after filter: "
            f"train {before[0]}→{len(train_ids)}, "
            f"val {before[1]}→{len(val_ids)}, "
            f"test {before[2]}→{len(test_ids)}"
        )
        if len(train_ids) == 0 or len(val_ids) == 0 or len(test_ids) == 0:
            raise SystemExit("Date filter removed an entire split; widen the window.")

    y_train = _labels_for_ids(manifest, train_ids)
    y_val = _labels_for_ids(manifest, val_ids)
    y_test = _labels_for_ids(manifest, test_ids)

    train_side = build_side_matrix(train_ids, meta_by_id, source_hasher)
    val_side = build_side_matrix(val_ids, meta_by_id, source_hasher)
    test_side = build_side_matrix(test_ids, meta_by_id, source_hasher)

    x_train = np.concatenate([train_emb, train_side], axis=1)
    x_val = np.concatenate([val_emb, val_side], axis=1)
    x_test = np.concatenate([test_emb, test_side], axis=1)
    print(
        f"Features: emb={train_emb.shape[1]} + side={train_side.shape[1]} "
        f"→ {x_train.shape[1]} (source_hash_dim={source_hash_dim})"
    )

    sample_weight = None
    if use_sample_weight:
        sample_weight = _weights_for_ids(manifest, train_ids)
        if sample_weight is not None:
            print(
                f"sample_weight: mean={float(sample_weight.mean()):.3f} "
                f"min={float(sample_weight.min()):.3f} max={float(sample_weight.max()):.3f}"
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
    if sample_weight is not None:
        clf.fit(x_train, y_train, sample_weight=sample_weight)
    else:
        clf.fit(x_train, y_train)
    val_f1 = float(
        f1_score(y_val, clf.predict(x_val), average="macro", zero_division=0)
    )
    print(f"MLP: val_macro_f1={val_f1:.4f} (n_iter_={clf.n_iter_})")

    test_pred = clf.predict(x_test)
    report = classification_report(
        y_test,
        test_pred,
        target_names=list(CLASS_NAMES),
        digits=4,
        zero_division=0,
    )
    test_strata = _stratum_for_ids(manifest, test_ids)
    slice_metrics = metrics_for_predictions(
        y_test, test_pred, ids=test_ids, strata=test_strata
    )
    schema = feature_schema(source_hash_dim=source_hash_dim)
    date_filter = None
    if min_created is not None:
        date_filter = {
            "min_created": min_created.isoformat(),
            "last_years": last_years,
            "min_date": min_date,
            "n_reports": len(keep_ids or []),
        }
    metrics = {
        "accuracy": slice_metrics["accuracy"],
        "macro_f1": slice_metrics["macro_f1"],
        "weighted_f1": slice_metrics["weighted_f1"],
        "per_class_f1": slice_metrics["per_class_f1"],
        "confusion_matrix": slice_metrics["confusion_matrix"],
        "by_stratum": slice_metrics.get("by_stratum"),
        "classification_report": report,
        "test_size": int(len(y_test)),
        "feature_schema": schema,
        "embeddings_dir": str(embeddings_dir),
        "title_mode": "plain+side_features",
        "date_filter": date_filter,
        "used_sample_weight": sample_weight is not None,
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": clf,
        "class_names": list(CLASS_NAMES),
        "head": "mlp",
        "title_mode": "plain+side_features",
        "encoder": MODEL2VEC_NAME,
        "feature_schema": schema,
        "source_hasher": source_hasher,
        "source_hash_dim": source_hash_dim,
        "hidden_layer_sizes": list(hidden_layers),
        "alpha": alpha,
        "best_val_macro_f1": val_f1,
        "n_iter": int(clf.n_iter_),
        "date_filter": date_filter,
        "used_sample_weight": sample_weight is not None,
    }
    joblib.dump(bundle, model_path)
    summary = {
        "best_val_macro_f1": val_f1,
        "test_macro_f1": metrics["macro_f1"],
        "test_accuracy": metrics["accuracy"],
        "test_weighted_f1": metrics["weighted_f1"],
        "by_stratum": metrics.get("by_stratum"),
        "feature_dim": int(x_train.shape[1]),
        "source_hash_dim": source_hash_dim,
        "train_size": int(len(y_train)),
        "val_size": int(len(y_val)),
        "test_size": int(len(y_test)),
        "embeddings_dir": str(embeddings_dir),
        "model_path": str(model_path),
        "date_filter": date_filter,
        "used_sample_weight": sample_weight is not None,
    }
    suffix = metrics_suffix or ""
    history_path = METRICS_DIR / f"side_features_train_history{suffix}.json"
    test_path = METRICS_DIR / f"side_features_test_metrics{suffix}.json"
    history_path.write_text(json.dumps(summary, indent=2))
    test_path.write_text(json.dumps(metrics, indent=2))

    print(report)
    print("macro_f1:", metrics["macro_f1"])
    print("accuracy:", metrics["accuracy"])
    if metrics.get("by_stratum"):
        print("by_stratum:", json.dumps(metrics["by_stratum"], indent=2))
    print(f"Saved model → {model_path}")
    print(f"Wrote {test_path}")
    return metrics


def predict_title(
    title: str,
    *,
    model_path: Path = MODEL_SIDE_FEATURES_PATH,
    has_file: bool = False,
    file_pagecount: int | None = None,
    source_id: str | int | None = None,
    encoder_name: str = MODEL2VEC_NAME,
    encoder=None,
) -> dict:
    title = (title or "").strip()
    if not title:
        raise ValueError("Empty title")
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Train first with scripts/train_side_features.py"
        )

    bundle = joblib.load(model_path)
    model = bundle["model"]
    class_names = list(bundle.get("class_names") or CLASS_NAMES)
    source_hasher = bundle.get("source_hasher") or make_source_hasher(
        int(bundle.get("source_hash_dim") or SIDE_SOURCE_HASH_DIM)
    )

    if encoder is None:
        encoder = load_encoder(bundle.get("encoder") or encoder_name)
    emb = np.asarray(encoder.encode([title], max_length=None), dtype=np.float32)
    side = build_side_vector(
        has_file=has_file,
        file_pagecount=file_pagecount,
        source_id=source_id,
        source_hasher=source_hasher,
    )[None, :]
    x = np.concatenate([emb, side], axis=1)

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(x)[0]
    else:
        pred = int(model.predict(x)[0])
        probs = np.zeros(len(class_names), dtype=np.float64)
        probs[pred] = 1.0
    idx = int(np.argmax(probs))
    return {
        "label": class_names[idx],
        "title_mode": "plain+side_features",
        "input_text": title,
        "side_features": {
            "has_file": bool(has_file),
            "file_pagecount": file_pagecount,
            "source_id": _normalize_source_id(source_id),
            "page_bin": pagecount_bin(
                _as_bool_has_file(has_file), _as_optional_int(file_pagecount)
            ),
        },
        "probabilities": {
            name: float(prob) for name, prob in zip(class_names, probs)
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train/eval/predict Model2Vec + structured side features "
            "(has_file, page bins, hashed source_id)"
        )
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--embeddings-dir", type=Path, default=EMBEDDINGS_DIR)
    parser.add_argument("--model-path", type=Path, default=MODEL_SIDE_FEATURES_PATH)
    parser.add_argument(
        "--source-hash-dim",
        type=int,
        default=SIDE_SOURCE_HASH_DIM,
        help="FeatureHasher width for source_id (default 16)",
    )
    parser.add_argument("--hidden", type=int, nargs="+", default=list(MLP_HIDDEN_LAYERS))
    parser.add_argument("--alpha", type=float, default=MLP_ALPHA)
    parser.add_argument("--max-iter", type=int, default=MLP_MAX_ITER)
    parser.add_argument(
        "--predict",
        type=str,
        default=None,
        help="If set, run inference instead of train/eval",
    )
    parser.add_argument("--has-file", action="store_true")
    parser.add_argument("--pagecount", type=int, default=None)
    parser.add_argument(
        "--source-id",
        type=str,
        default="",
        help="ReliefWeb source id at create time (e.g. 1255)",
    )
    parser.add_argument(
        "--last-years",
        type=int,
        default=None,
        help="Only use reports with date_created in the last N years (train/val/test)",
    )
    parser.add_argument(
        "--min-date",
        type=str,
        default=None,
        help="Only use reports with date_created >= this ISO date (e.g. 2016-01-01)",
    )
    parser.add_argument(
        "--metrics-suffix",
        type=str,
        default="",
        help="Suffix for metrics filenames (e.g. _intake)",
    )
    parser.add_argument(
        "--no-sample-weight",
        action="store_true",
        help="Ignore sample_weight column even if present in manifest",
    )
    args = parser.parse_args(argv)

    if args.predict is not None:
        result = predict_title(
            args.predict,
            model_path=args.model_path,
            has_file=args.has_file,
            file_pagecount=args.pagecount,
            source_id=args.source_id or None,
        )
        print(json.dumps(result, indent=2))
        return

    model_path = args.model_path
    metrics_suffix = args.metrics_suffix or ""
    if args.last_years is not None:
        metrics_suffix = metrics_suffix or f"_last{args.last_years}y"
        if model_path == MODEL_SIDE_FEATURES_PATH:
            model_path = ARTIFACTS_DIR / f"model_side_features_last{args.last_years}y.joblib"
    elif args.min_date:
        safe = args.min_date.replace(":", "").replace("+", "")
        metrics_suffix = metrics_suffix or f"_since_{safe}"
        if model_path == MODEL_SIDE_FEATURES_PATH:
            model_path = ARTIFACTS_DIR / f"model_side_features_since_{safe}.joblib"

    train_and_evaluate(
        manifest_path=args.manifest,
        embeddings_dir=args.embeddings_dir,
        model_path=model_path,
        source_hash_dim=args.source_hash_dim,
        hidden_layers=tuple(args.hidden),
        alpha=args.alpha,
        max_iter=args.max_iter,
        last_years=args.last_years,
        min_date=args.min_date,
        metrics_suffix=metrics_suffix,
        use_sample_weight=not args.no_sample_weight,
    )


if __name__ == "__main__":
    main()
