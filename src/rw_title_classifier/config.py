"""Paths, class labels, and runtime settings."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
CATALOG_PATH = DATA_DIR / "catalog.csv"
MANIFEST_PATH = DATA_DIR / "manifest.csv"
INTAKE_MANIFEST_PATH = DATA_DIR / "intake_manifest.csv"
INTAKE_CORPUS_JSONL = (
    DATA_DIR / "report-final-classify-corpus-20261118-025142.jsonl"
)
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
EMBEDDINGS_INTAKE_DIR = EMBEDDINGS_DIR / "intake"
EMBEDDINGS_ENHANCED_DIR = EMBEDDINGS_DIR / "enhanced"
ARTIFACTS_DIR = ROOT / "artifacts"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
MODEL_SIDE_FEATURES_PATH = ARTIFACTS_DIR / "model_side_features.joblib"
MODEL_SIDE_FEATURES_INTAKE_PATH = ARTIFACTS_DIR / "model_side_features_intake.joblib"
LABELS_PATH = ARTIFACTS_DIR / "labels.json"

RELIEFWEB_API_APPNAME = os.getenv("RELIEFWEB_API_APPNAME", "")
RELIEFWEB_API_URL = os.getenv(
    "RELIEFWEB_API_URL", "https://api.reliefweb.int/v2"
).rstrip("/")

# 11 ReliefWeb content formats (exact facet names)
CLASS_NAMES = (
    "News and Press Release",
    "Situation Report",
    "Map",
    "Infographic",
    "Analysis",
    "Other",
    "Assessment",
    "Manual and Guideline",
    "Appeal",
    "UN Document",
    "Evaluation and Lessons Learned",
)
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {i: name for name, i in CLASS_TO_IDX.items()}
CLASS_NAME_SET = frozenset(CLASS_NAMES)

MODEL2VEC_NAME = "minishlab/potion-multilingual-128M"

DEFAULT_LIMIT_PER_CLASS = 15_000
API_PAGE_LIMIT = 1000

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10
SPLIT_SEED = 42

# Classifier head (MLP default; LR kept for ablations)
DEFAULT_HEAD = "mlp"
DEFAULT_C_GRID = (0.1, 1.0, 10.0)
LR_MAX_ITER = 2000
MLP_HIDDEN_LAYERS = (512, 128)
MLP_ALPHA = 1e-4
MLP_MAX_ITER = 100
MLP_SEED = 42

# Enhanced-title metadata tokens
TITLE_MODE_PLAIN = "plain"
TITLE_MODE_ENHANCED = "enhanced"
DEFAULT_TITLE_MODE = TITLE_MODE_PLAIN

# Structured side features (plain title emb + metadata vector)
SIDE_SOURCE_HASH_DIM = 16
