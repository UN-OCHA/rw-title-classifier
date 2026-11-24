"""Unit tests for enhanced-title helpers."""

from rw_title_classifier.title_enhance import (
    enhance_title,
    pagecount_bin,
)


def test_pagecount_bins():
    assert pagecount_bin(False, None) == "none"
    assert pagecount_bin(True, None) == "unknown"
    assert pagecount_bin(True, 1) == "1"
    assert pagecount_bin(True, 5) == "short"
    assert pagecount_bin(True, 18) == "medium"
    assert pagecount_bin(True, 40) == "long"
    assert pagecount_bin(True, 80) == "vlong"


def test_enhance_title_with_sources_and_pages():
    text = enhance_title(
        "Afghanistan: Flash Appeal",
        has_file=True,
        file_pagecount=18,
        source_shortnames="IOM|UNHCR",
    )
    # Only the first source is used (aligns with create-time predict).
    assert text == "[src=IOM] [pages=medium] Afghanistan: Flash Appeal"


def test_enhance_title_no_file():
    text = enhance_title("Press release", has_file=False, source_shortnames="")
    assert text == "[pages=none] Press release"
