"""Unit tests for rw_content_classifier (no network)."""

from pathlib import Path

from rw_content_classifier.fetch_pdf import first_file_url
from rw_content_classifier.side_features import build_multimodal_side
from rw_content_classifier.text_utils import apply_view, html_to_text, word_bucket, word_count


def test_html_to_text_and_prefix():
    assert "Hello" in html_to_text("<p>Hello <b>world</b></p>")
    assert apply_view("a b c d e", "prefix_1024").startswith("a b")
    assert word_count("one two three") == 3
    assert word_bucket(0) == "empty"
    assert word_bucket(200) == "151_400"


def test_first_file_url_from_list():
    fields = {
        "file": [
            {"id": 1, "url": "https://example.com/a.pdf", "pagecount": 3},
        ]
    }
    assert first_file_url(fields) == "https://example.com/a.pdf"


def test_first_file_url_missing():
    assert first_file_url({}) is None
    assert first_file_url({"file": []}) is None


def test_multimodal_side_dim():
    vec = build_multimodal_side(
        has_file=True,
        pagecount=8,
        source_id="1503",
        word_count=200,
    )
    # title side 1+7+16 + word bucket 7
    assert vec.shape == (1 + 7 + 16 + 7,)
    assert float(vec.sum()) >= 3.0


def test_queue_build_idempotent(tmp_path: Path):
    import pandas as pd
    from rw_content_classifier.queue import build_content_queue

    catalog = tmp_path / "catalog.csv"
    rows = []
    formats = [
        "News and Press Release",
        "Situation Report",
        "Analysis",
    ]
    # Minimal catalog: only 3 classes present — others empty
    rid = 1
    for fmt in formats:
        for _ in range(5):
            rows.append(
                {
                    "report_id": rid,
                    "title": f"t{rid}",
                    "format_id": 1,
                    "format_name": fmt,
                    "date_created": "2024-01-01T00:00:00+00:00",
                    "has_file": 0,
                    "file_pagecount": "",
                    "source_id": "1",
                    "source_ids": "1",
                    "source_shortnames": "X",
                }
            )
            rid += 1
    # Pad other class names with 0 rows — queue only samples existing
    pd.DataFrame(rows).to_csv(catalog, index=False)
    out = tmp_path / "queue.csv"
    q1 = build_content_queue(
        catalog_path=catalog,
        out_path=out,
        limit_per_class=10,
        last_years=None,
        refresh=True,
    )
    assert len(q1) == 15
    q2 = build_content_queue(
        catalog_path=catalog,
        out_path=out,
        limit_per_class=10,
        last_years=None,
        refresh=False,
    )
    assert len(q2) == len(q1)
