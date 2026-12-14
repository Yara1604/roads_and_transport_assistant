# Test deterministic things: Document IDs, chunk IDs, metadata,
# page locator suriving parsing, re-ingestion not creating duplicates
import pytest
import csv
import json
import re
from pathlib import Path

from app.ingestion import load_documents

def test_load_documents_empty_folder(tmp_path):
    # Arrange
    source_folder = tmp_path / "source"
    source_folder.mkdir()

    processed_folder = tmp_path / "processed"

    # Act
    result = load_documents(
        source_folder=str(source_folder),
        processed_folder=str(processed_folder)
    )

    # Assert
    assert result == []




def test_load_documents_missing_manifest(tmp_path):
    source_folder = tmp_path / "source"
    source_folder.mkdir()

    manifest_path = tmp_path / "missing_manifest.csv"

    with pytest.raises(
        FileNotFoundError,
        match="Manifest not found"
    ):
        load_documents(
            source_folder=str(source_folder),
            processed_folder=str(tmp_path / "processed"),
            manifest_path=str(manifest_path)
        )

def test_load_documents_manifest_missing_required_columns(tmp_path):
    source_folder = tmp_path / "source"
    source_folder.mkdir()
    manifest_path = tmp_path / "corpus_manifest.csv"

    manifest_path.write_text(
        "title,local_file\n"
        "Test Law,test.pdf\n",
        encoding="utf-8"
    )
    manifest_file = Path(manifest_path)

    with pytest.raises(ValueError, match="Manifest is missing required columns: document_id, primary_category"):
        load_documents(
                    source_folder=str(source_folder),
                    processed_folder=str(tmp_path / "processed"),
                    manifest_path=str(manifest_path)
                )
    
def test_load_documents_invalid_category(tmp_path):
    source_folder = tmp_path / "source"
    source_folder.mkdir()

    manifest_path = tmp_path / "corpus_manifest.csv"

    manifest_path.write_text(
        "document_id,title,local_file,primary_category\n"
        "1,Test Law,test.pdf,Healthcare\n",
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="Manifest document must have primary_category exactly"
    ):
        load_documents(
            source_folder=str(source_folder),
            processed_folder=str(tmp_path / "processed"),
            manifest_path=str(manifest_path)
        )