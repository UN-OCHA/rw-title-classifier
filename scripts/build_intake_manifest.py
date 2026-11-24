#!/usr/bin/env python3
"""CLI: build intake+catalog manifest for editorial title MLP retrain."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rw_title_classifier.intake_corpus import main  # noqa: E402

if __name__ == "__main__":
    main()
