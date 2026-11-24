"""Sklearn-free inference for the side-features MLP (numpy only).

Matches training-time FeatureHasher(dict, alternate_sign=False) via MurmurHash3
and MLPClassifier forward (relu hidden + softmax output).
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

PAGE_BIN_ORDER = (
    "none",
    "unknown",
    "1",
    "short",
    "medium",
    "long",
    "vlong",
)


def murmurhash3_32(data: bytes, seed: int = 0) -> int:
    """x86 32-bit MurmurHash3; return signed int32 (sklearn-compatible)."""
    length = len(data)
    nblocks = length // 4
    h1 = seed & 0xFFFFFFFF
    c1 = 0xCC9E2D51
    c2 = 0x1B873593

    for block_start in range(0, nblocks * 4, 4):
        k1 = struct.unpack_from("<I", data, block_start)[0]
        k1 = (k1 * c1) & 0xFFFFFFFF
        k1 = ((k1 << 15) | (k1 >> 17)) & 0xFFFFFFFF
        k1 = (k1 * c2) & 0xFFFFFFFF
        h1 ^= k1
        h1 = ((h1 << 13) | (h1 >> 19)) & 0xFFFFFFFF
        h1 = (h1 * 5 + 0xE6546B64) & 0xFFFFFFFF

    tail_index = nblocks * 4
    k1 = 0
    tail_size = length & 3
    if tail_size >= 3:
        k1 ^= data[tail_index + 2] << 16
    if tail_size >= 2:
        k1 ^= data[tail_index + 1] << 8
    if tail_size >= 1:
        k1 ^= data[tail_index]
        k1 = (k1 * c1) & 0xFFFFFFFF
        k1 = ((k1 << 15) | (k1 >> 17)) & 0xFFFFFFFF
        k1 = (k1 * c2) & 0xFFFFFFFF
        h1 ^= k1

    h1 ^= length
    h1 ^= h1 >> 16
    h1 = (h1 * 0x85EBCA6B) & 0xFFFFFFFF
    h1 ^= h1 >> 13
    h1 = (h1 * 0xC2B2AE35) & 0xFFFFFFFF
    h1 ^= h1 >> 16
    if h1 >= 2**31:
        h1 -= 2**32
    return int(h1)


def hash_feature_index(name: str, n_features: int) -> int:
    """Bucket index matching sklearn FeatureHasher (alternate_sign irrelevant for index)."""
    h = murmurhash3_32(str(name).encode("utf-8"), seed=0)
    if h == -2147483648:
        return (2147483647 - (n_features - 1)) % n_features
    return abs(h) % n_features


def hash_source_id(source_id: str, n_features: int) -> np.ndarray:
    """One-hot-ish hashed source id vector (FeatureHasher dict, alternate_sign=False)."""
    out = np.zeros(n_features, dtype=np.float32)
    key = (source_id or "").strip()
    if not key:
        return out
    out[hash_feature_index(key, n_features)] = 1.0
    return out


def pagecount_bin(has_file: bool, pagecount: int | None) -> str:
    if not has_file:
        return "none"
    if pagecount is None or pagecount <= 0:
        return "unknown"
    if pagecount == 1:
        return "1"
    if pagecount <= 8:
        return "short"
    if pagecount <= 24:
        return "medium"
    if pagecount <= 64:
        return "long"
    return "vlong"


def build_side_features(
    *,
    has_file: bool = False,
    pagecount: int | None = None,
    source_id: str | int | None = None,
    source_hash_dim: int = 16,
    page_bins: tuple[str, ...] = PAGE_BIN_ORDER,
) -> np.ndarray:
    """Return side vector: has_file (1) + page one-hot + source_id hash."""
    has = bool(has_file)
    bin_name = pagecount_bin(has, pagecount)
    page = np.zeros(len(page_bins), dtype=np.float32)
    try:
        page[page_bins.index(bin_name)] = 1.0
    except ValueError:
        page[page_bins.index("unknown")] = 1.0
    sid = ""
    if source_id is not None and str(source_id).strip():
        text = str(source_id).strip().split("|", 1)[0].strip()
        try:
            sid = str(int(float(text)))
        except (TypeError, ValueError):
            sid = text
    return np.concatenate(
        [
            np.asarray([1.0 if has else 0.0], dtype=np.float32),
            page,
            hash_source_id(sid, source_hash_dim),
        ]
    ).astype(np.float32)


def mlp_forward(
    x: np.ndarray,
    coefs: list[np.ndarray],
    intercepts: list[np.ndarray],
) -> np.ndarray:
    """MLPClassifier-style forward: relu hidden layers, raw logits out."""
    activation = x
    for i, (coef, intercept) in enumerate(zip(coefs, intercepts)):
        activation = activation @ coef + intercept
        if i < len(coefs) - 1:
            activation = np.maximum(activation, 0.0)
    return activation


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class SideFeaturesModel:
    """Loaded sklearn-free side-features classifier."""

    def __init__(
        self,
        *,
        class_names: list[str],
        coefs: list[np.ndarray],
        intercepts: list[np.ndarray],
        source_hash_dim: int,
        page_bins: list[str],
        out_activation: str = "softmax",
    ) -> None:
        self.class_names = list(class_names)
        self.coefs = [np.asarray(c, dtype=np.float32) for c in coefs]
        self.intercepts = [np.asarray(b, dtype=np.float32) for b in intercepts]
        self.source_hash_dim = int(source_hash_dim)
        self.page_bins = tuple(page_bins)
        self.out_activation = out_activation

    @property
    def side_dim(self) -> int:
        return 1 + len(self.page_bins) + self.source_hash_dim

    def side_features(
        self,
        *,
        has_file: bool = False,
        pagecount: int | None = None,
        source_id: str | int | None = None,
    ) -> np.ndarray:
        return build_side_features(
            has_file=has_file,
            pagecount=pagecount,
            source_id=source_id,
            source_hash_dim=self.source_hash_dim,
            page_bins=self.page_bins,
        )

    def predict_proba_from_features(self, x: np.ndarray) -> np.ndarray:
        if x.ndim == 1:
            x = x[None, :]
        logits = mlp_forward(x.astype(np.float32), self.coefs, self.intercepts)
        if self.out_activation == "softmax":
            return softmax(logits)
        # binary logistic fallback
        probs = 1.0 / (1.0 + np.exp(-logits))
        return probs


def save_infer_bundle(
    path: Path,
    *,
    class_names: list[str],
    coefs: list[np.ndarray],
    intercepts: list[np.ndarray],
    source_hash_dim: int,
    page_bins: list[str],
    out_activation: str,
    meta_extra: dict[str, Any] | None = None,
) -> Path:
    """Write ``model.npz`` (+ sibling ``meta.json``). ``path`` may be a dir or .npz file."""
    path = Path(path)
    if path.suffix == ".npz":
        npz_path = path
        out_dir = path.parent
    else:
        out_dir = path
        npz_path = out_dir / "model.npz"
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    for i, coef in enumerate(coefs):
        arrays[f"coef_{i}"] = np.asarray(coef, dtype=np.float32)
    for i, intercept in enumerate(intercepts):
        arrays[f"intercept_{i}"] = np.asarray(intercept, dtype=np.float32)
    np.savez_compressed(npz_path, **arrays)
    meta = {
        "class_names": list(class_names),
        "n_layers": len(coefs),
        "source_hash_dim": int(source_hash_dim),
        "page_bins": list(page_bins),
        "out_activation": out_activation,
        "concat_order": [
            "embedding",
            "has_file",
            "page_bin_onehot",
            "source_id_hash",
        ],
        "title_mode": "plain+side_features",
        "source_key": "source_id",
    }
    if meta_extra:
        meta.update(meta_extra)
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    return out_dir


def load_infer_bundle(model_dir_or_npz: Path | str) -> SideFeaturesModel:
    """Load from a directory containing model.npz + meta.json, or an .npz path."""
    root = Path(model_dir_or_npz)
    if root.is_dir():
        npz_path = root / "model.npz"
        meta_path = root / "meta.json"
    else:
        npz_path = root
        meta_path = root.parent / "meta.json"
    if not npz_path.exists():
        raise FileNotFoundError(f"Model weights not found: {npz_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Model meta not found: {meta_path}")
    meta = json.loads(meta_path.read_text())
    data = np.load(npz_path)
    n_layers = int(meta["n_layers"])
    coefs = [data[f"coef_{i}"] for i in range(n_layers)]
    intercepts = [data[f"intercept_{i}"] for i in range(n_layers)]
    return SideFeaturesModel(
        class_names=list(meta["class_names"]),
        coefs=coefs,
        intercepts=intercepts,
        source_hash_dim=int(meta["source_hash_dim"]),
        page_bins=list(meta["page_bins"]),
        out_activation=str(meta.get("out_activation") or "softmax"),
    )
