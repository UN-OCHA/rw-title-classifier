"""Unit tests for structured side-feature vectors."""

import pandas as pd

from rw_title_classifier.side_features import (
    PAGE_BIN_ORDER,
    build_side_vector,
    make_source_hasher,
    resolve_min_created,
)


def test_resolve_last_years():
    cutoff = resolve_min_created(
        last_years=10,
        now=pd.Timestamp("2026-11-13", tz="UTC").to_pydatetime(),
    )
    assert cutoff is not None
    assert cutoff.year == 2016
    assert cutoff.month == 11


def test_side_vector_shape_and_page_bin():
    hasher = make_source_hasher(16)
    vec = build_side_vector(
        has_file=True,
        file_pagecount=18,
        source_id=1255,
        source_hasher=hasher,
    )
    assert vec.shape == (1 + len(PAGE_BIN_ORDER) + 16,)
    assert vec[0] == 1.0
    # pages=medium is index 4 in PAGE_BIN_ORDER (none, unknown, 1, short, medium, ...)
    assert vec[1 + PAGE_BIN_ORDER.index("medium")] == 1.0


def test_missing_source_still_fixed_width():
    hasher = make_source_hasher(8)
    vec = build_side_vector(
        has_file=False,
        file_pagecount=None,
        source_id="",
        source_hasher=hasher,
    )
    assert vec.shape == (1 + len(PAGE_BIN_ORDER) + 8,)
    assert vec[0] == 0.0
    assert vec[1 + PAGE_BIN_ORDER.index("none")] == 1.0
