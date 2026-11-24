"""Paths and defaults for the title+content pilot."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
CATALOG_PATH = DATA_DIR / "catalog.csv"
CONTENT_QUEUE_PATH = DATA_DIR / "content_queue.csv"
CONTENT_MANIFEST_PATH = DATA_DIR / "content_manifest.csv"

BODIES_DIR = DATA_DIR / "bodies"
BODIES_INDEX_PATH = BODIES_DIR / "index.jsonl"
PDFS_DIR = DATA_DIR / "pdfs"
PDFS_INDEX_PATH = PDFS_DIR / "index.jsonl"
PDF_TEXT_DIR = DATA_DIR / "pdf_text"
CONTENT_DIR = DATA_DIR / "content"

EMBEDDINGS_CONTENT_DIR = DATA_DIR / "embeddings" / "content"
EMBEDDINGS_TITLE_DIR = EMBEDDINGS_CONTENT_DIR / "title"
EMBEDDINGS_BODY_DIR = EMBEDDINGS_CONTENT_DIR / "body_prefix_1024"

ARTIFACTS_DIR = ROOT / "artifacts" / "content" / "title_content"
TITLE_MODEL_DEFAULT = ROOT / "artifacts" / "model_side_features_last10y.joblib"
if not TITLE_MODEL_DEFAULT.exists():
    TITLE_MODEL_DEFAULT = ROOT / "artifacts" / "model_side_features.joblib"

RELIEFWEB_API_APPNAME = os.getenv("RELIEFWEB_API_APPNAME", "")
RELIEFWEB_API_URL = os.getenv(
    "RELIEFWEB_API_URL", "https://api.reliefweb.int/v2"
).rstrip("/")

# Reuse 11-class names from title package when available
try:
    from rw_title_classifier.config import CLASS_NAMES, CLASS_TO_IDX, CLASS_NAME_SET
except ImportError:  # pragma: no cover
    CLASS_NAMES = ()
    CLASS_TO_IDX = {}
    CLASS_NAME_SET = frozenset()

MODEL2VEC_NAME = "minishlab/potion-multilingual-128M"
CONTENT_VIEW = "prefix_1024"
CONTENT_PREFIX_WORDS = 1024
PDF_MAX_PAGES = 3

DEFAULT_LIMIT_PER_CLASS = 3_000
API_BATCH_SIZE = 100
SPLIT_SEED = 42
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

MLP_HIDDEN_LAYERS = (512, 128)
MLP_ALPHA = 1e-4
MLP_MAX_ITER = 100
MLP_SEED = 42
SOURCE_HASH_DIM = 16

PDF_API_FIELDS = [
    "id",
    "title",
    "format.name",
    "body",
    "file.id",
    "file.url",
    "file.filename",
    "file.mimetype",
    "file.pagecount",
    "source.id",
    "date.created",
]

BODY_API_FIELDS = [
    "id",
    "title",
    "format.name",
    "body",
    "date.created",
    "file.id",
    "source.id",
]
