# Test filters and RRF deduplication
import pytest

from app.retrieval import (
    _matches_metadata_filters,
    _validate_simple_filters,
    _normalize_chroma_filter,
)


def test_matching_metadata_year():
    metadata = {"year": 2024, "type": "Law", "primary_category": "Roads and Transport"}

    filter = {"year": 2024}

    result = _matches_metadata_filters(metadata, filter)
    assert result is True


def test_nonmatching_metadata_year():
    metadata = {"year": 2024, "type": "Law", "primary_category": "Roads and Transport"}

    filter = {"year": 2026}

    result = _matches_metadata_filters(metadata, filter)
    assert result is False


def test_validate_filters_valid():
    filter = {"year": 2026}

    assert _validate_simple_filters(filter) is None


def test_validate_filters_invalid():
    filter = {"$year": "2020"}
    with pytest.raises(
        ValueError, match="Filters must use simple field:value equality, "
    ):
        _validate_simple_filters(filter)


def test_normalize_chroma_filter():
    filters = {"year": 2024, "type": "Law"}
    result = _normalize_chroma_filter(filters)
    assert result == {"$and": [{"year": 2024}, {"type": "Law"}]}