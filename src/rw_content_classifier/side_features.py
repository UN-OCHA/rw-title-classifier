"""Side features for title+content: title side (has_file/pages/source) + word bucket."""

from __future__ import annotations

from typing import Any

import numpy as np

from rw_content_classifier.config import SOURCE_HASH_DIM
from rw_content_classifier.text_utils import WORD_BUCKET_ORDER, word_bucket
from rw_title_classifier.side_features_infer import (
    PAGE_BIN_ORDER,
    build_side_features as build_title_side,
)


def build_multimodal_side(
    *,
    has_file: bool = False,
    pagecount: int | None = None,
    source_id: str | int | None = None,
    word_count: int = 0,
    source_hash_dim: int = SOURCE_HASH_DIM,
) -> np.ndarray:
    """title side (1+7+16) ‖ word-bucket one-hot (7)."""
    title_side = build_title_side(
        has_file=has_file,
        pagecount=pagecount,
        source_id=source_id,
        source_hash_dim=source_hash_dim,
        page_bins=PAGE_BIN_ORDER,
    )
    bucket = word_bucket(int(word_count))
    words = np.zeros(len(WORD_BUCKET_ORDER), dtype=np.float32)
    try:
        words[WORD_BUCKET_ORDER.index(bucket)] = 1.0
    except ValueError:
        words[0] = 1.0
    return np.concatenate([title_side, words]).astype(np.float32)


def as_optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None
