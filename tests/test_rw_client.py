"""Unit tests for title/format parsing (no network)."""

from rw_title_classifier.rw_client import parse_report_item


def test_parse_report_item_ok():
    item = {
        "id": "99",
        "fields": {
            "id": 99,
            "title": "  Syria: Situation Report No. 12  ",
            "format": [{"id": 10, "name": "Situation Report"}],
            "date": {"created": "2015-03-01T12:00:00+00:00"},
            "file": [{"id": 1, "pagecount": 12}],
            "source": [
                {"id": 1255, "name": "World Food Programme", "shortname": "WFP"},
                {"id": 1503, "name": "OCHA", "shortname": "OCHA"},
            ],
        },
    }
    row = parse_report_item(item)
    assert row is not None
    assert row["report_id"] == 99
    assert row["title"] == "Syria: Situation Report No. 12"
    assert row["format_name"] == "Situation Report"
    assert row["format_id"] == 10
    assert row["date_created"] == "2015-03-01T12:00:00+00:00"
    assert row["has_file"] == 1
    assert row["file_pagecount"] == "12"
    assert row["source_id"] == "1255"
    assert row["source_ids"] == "1255|1503"
    assert row["source_shortnames"] == "WFP|OCHA"


def test_parse_without_file_or_source():
    item = {
        "fields": {
            "id": 5,
            "title": "No attachment",
            "format": [{"id": 8, "name": "News and Press Release"}],
        }
    }
    row = parse_report_item(item)
    assert row is not None
    assert row["date_created"] == ""
    assert row["has_file"] == 0
    assert row["file_pagecount"] == ""
    assert row["source_id"] == ""
    assert row["source_ids"] == ""
    assert row["source_shortnames"] == ""


def test_parse_skips_empty_title():
    item = {"fields": {"id": 1, "title": "  ", "format": [{"id": 8, "name": "News and Press Release"}]}}
    assert parse_report_item(item) is None


def test_parse_skips_unknown_format():
    item = {
        "fields": {
            "id": 2,
            "title": "Something",
            "format": [{"id": 38974, "name": "Interactive"}],
        }
    }
    assert parse_report_item(item) is None


def test_parse_uses_first_format():
    item = {
        "fields": {
            "id": 3,
            "title": "Mixed",
            "format": [
                {"id": 12, "name": "Map"},
                {"id": 12570, "name": "Infographic"},
            ],
        }
    }
    row = parse_report_item(item)
    assert row is not None
    assert row["format_name"] == "Map"
