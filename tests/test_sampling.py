"""Unit tests for stratified sampling (no network)."""

import pandas as pd

from rw_title_classifier.config import CLASS_NAMES
from rw_title_classifier.dataset_build import sample_from_catalog, sample_per_class


def _fake_catalog() -> pd.DataFrame:
    rows = []
    rid = 1
    for name in CLASS_NAMES:
        for _ in range(20):
            rows.append(
                {
                    "report_id": rid,
                    "title": f"{name} title {rid}",
                    "format_id": rid,
                    "format_name": name,
                }
            )
            rid += 1
    return pd.DataFrame(rows)


def test_sample_per_class_cap():
    frame = _fake_catalog()
    maps = frame[frame["format_name"] == "Map"]
    sampled = sample_per_class(maps, 5, seed=42)
    assert len(sampled) == 5
    assert sample_per_class(maps, 5, seed=42)["report_id"].tolist() == sampled[
        "report_id"
    ].tolist()


def test_sample_from_catalog_limit():
    catalog = _fake_catalog()
    manifest = sample_from_catalog(catalog, limit_per_class=7, seed=42)
    counts = manifest["label"].value_counts().to_dict()
    assert all(counts[name] == 7 for name in CLASS_NAMES)
    assert set(manifest["split"]) <= {"train", "val", "test"}
    assert len(manifest) == 7 * len(CLASS_NAMES)
