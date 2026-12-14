import csv
import json
import re
from pathlib import Path

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.chunking import HybridChunker
from transformers import AutoTokenizer
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer

from docling_core.types import DoclingDocument
from langchain_core.documents import Document
import pandas as pd

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions

from app.config import DOCLING_MODELS_DIR


def load_documents(
    source_folder: str,
    processed_folder: str | None = None,
    manifest_path: str | None = None,
) -> list[dict]:

    pdf_paths = sorted(Path(source_folder).glob("*.pdf"))

    manifest_by_filename = None
    if manifest_path is not None:
        manifest_file = Path(manifest_path)
        if not manifest_file.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest_file}")

        with manifest_file.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            required_columns = {
                "document_id",
                "title",
                "local_file",
                "primary_category",
            }
            missing_columns = required_columns - set(reader.fieldnames or [])
            if missing_columns:
                raise ValueError(
                    "Manifest is missing required columns: "
                    + ", ".join(sorted(missing_columns))
                )

            manifest_by_filename = {}
            for row in reader:
                if row["primary_category"] != "Roads and Transport":
                    raise ValueError(
                        "Manifest document must have primary_category exactly "
                        "'Roads and Transport': "
                        f"{row['local_file']} has {row['primary_category']!r}"
                    )

                filename = Path(row["local_file"]).name
                if filename in manifest_by_filename:
                    raise ValueError(
                        f"Manifest contains more than one row for {filename}"
                    )
                manifest_by_filename[filename] = row

        pdf_filenames = {pdf_path.name for pdf_path in pdf_paths}
        missing_pdfs = sorted(set(manifest_by_filename) - pdf_filenames)
        if missing_pdfs:
            raise FileNotFoundError(
                "Manifest entries have no matching PDF in the source folder: "
                + ", ".join(missing_pdfs)
            )

        unlisted_pdfs = sorted(pdf_filenames - set(manifest_by_filename))
        if unlisted_pdfs:
            print(
                "Excluding PDFs not listed in the manifest: "
                + ", ".join(unlisted_pdfs)
            )

    pdf_options = PdfPipelineOptions(artifacts_path= DOCLING_MODELS_DIR)

    documents = []

    processed_dir = Path(processed_folder) if processed_folder else Path(source_folder).parent.parent / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    converter: DocumentConverter | None = None

    for fallback_document_id, pdf_path in enumerate(pdf_paths):
        manifest_entry = (
            manifest_by_filename.get(pdf_path.name)
            if manifest_by_filename is not None
            else None
        )
        if manifest_by_filename is not None and manifest_entry is None:
            continue

        title = manifest_entry["title"] if manifest_entry else pdf_path.stem
        document_id = (
            manifest_entry["document_id"]
            if manifest_entry
            else fallback_document_id
        )

        processed_path = processed_dir / f"{title}.json"

        try:
            if processed_path.exists():
                with processed_path.open("r", encoding="utf-8") as f:
                    doc_dict = json.load(f)
                doc = DoclingDocument.model_validate(doc_dict)
            else:
                if converter is None:
                    converter = DocumentConverter(
                        format_options= {InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options)})

                doc = converter.convert(pdf_path).document
                with processed_path.open("w", encoding="utf-8") as f:
                    json.dump(doc.model_dump(mode="json"), f, ensure_ascii=False, indent=2)
                print(f"Converted and saved: {processed_path.resolve()}")
        except Exception as e:
            print(f"Could not process {title}: {e}")
            continue

        documents.append(
            {
                "doc": doc,
                "document_id": document_id,
                "title": title,
                "source_file": str(pdf_path),
                "manifest": manifest_entry,
            }
        )

    return documents


def table_to_md(table, doc: DoclingDocument) -> str:
    table_df: pd.DataFrame = table.export_to_dataframe(
        doc=doc
    )  # table_df is the variable name, :pd is the type hint
    return table_df.to_markdown(index=False)


def chunk_documents(documents: list[dict], max_tokens: int = 512) -> list[Document]:

    tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2",
    local_files_only=True
    )

    chunker = HybridChunker(
        tokenizer=HuggingFaceTokenizer(
            tokenizer=tokenizer,
            max_tokens=max_tokens
        ),
        max_tokens=max_tokens,
        repeat_table_header=True
    )

    langchain_docs = []

    for document in documents:
        # Document level info
        doc = document["doc"]
        document_id = document["document_id"]
        title = document["title"]

        # Extract type
        if "No." in title:
            legislation_type = title.rsplit("No.", 1)[0].strip()
        else:
            legislation_type = None

        # Extract year

        year_match = re.search(r"\b(19|20)\d{2}\b", title)

        if year_match:
            year = int(year_match.group())
        else:
            year = None

        # Chunking
        chunk_iter = chunker.chunk(dl_doc=doc)

        for j, chunk in enumerate(chunk_iter):
            text = chunker.contextualize(chunk)

            chunk_id = f"{title}_{j}"

            # page number
            page = None
            if chunk.meta.doc_items:
                prov = chunk.meta.doc_items[0].prov
                if prov:
                    page = prov[0].page_no

            # Chroma metadata values must be scalar, so retain these fields as text.
            headings = " | ".join(chunk.meta.headings or [])
            captions = " | ".join(chunk.meta.captions or [])

            chunk_metadata = {
                "document_id": document_id,
                "chunk_id": chunk_id,
                "filename": title,
                "year": year,
                "type": legislation_type,
                "page": page,
                "headings": headings,
                "captions": captions,
                "source_file": document["source_file"],
                "primary_category": "Roads and Transport",
            }

            langchain_docs.append(Document(page_content=text, metadata=chunk_metadata))

    return langchain_docs
