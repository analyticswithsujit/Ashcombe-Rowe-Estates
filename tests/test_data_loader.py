import pytest

from src.config import load_settings
from src.data_loader import (
    DataError,
    load_faqs,
    load_properties,
    load_seller_postcodes,
)
from src.parsers import normalise_postcode


def test_real_files_load_completely():
    assert len(load_properties()) == 247
    assert len(load_seller_postcodes()) == 100
    assert len(load_faqs()) == 47


@pytest.mark.parametrize("raw", ["gu57aq", "GU5 7AQ", "  gu5   7aq "])
def test_postcode_is_normalised(raw):
    assert normalise_postcode(raw) == "GU5 7AQ"


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(DataError, match="not found"):
        load_faqs(tmp_path)


def test_missing_column_is_reported(tmp_path):
    (tmp_path / "faq.csv").write_text("faq_id,question\nFAQ-1,Hi\n", encoding="utf-8")
    with pytest.raises(DataError, match="missing columns"):
        load_faqs(tmp_path)


def test_bad_row_is_reported_with_line_number(tmp_path):
    (tmp_path / "seller_coverage.csv").write_text("postcode\nGU5 7AQ\nX\n", encoding="utf-8")
    with pytest.raises(DataError, match="line 3"):
        load_seller_postcodes(tmp_path)


def test_api_keys_are_not_printed(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "secret-value")
    settings = load_settings()
    assert settings.llm_api_key == "secret-value"
    assert "secret-value" not in repr(settings)
