"""05 · processor — parse raw binary formats to plain text, once.

    raw/<prefix>/file.txt|pdf|docx|pptx  --parse-->  processed/<prefix>/file.json

Called by the ingestion pipeline so PDFs/DOCX/PPTX are parsed a single time
in Backblaze B2, not on every vector-store rebuild. document_loader.py (04)
then reads the processed JSON records back.
"""

from __future__ import annotations

import io
import json
import logging
from typing import Any

from docx import Document as DocxReader
from pptx import Presentation
from pypdf import PdfReader

from hr_policy_rag.assisstant import config
from hr_policy_rag.assisstant.document_loader import extract_policy_category, get_b2_client

logger = logging.getLogger(__name__)

_RAW_TO_PROCESSED = {
    config.B2_HR_PREFIX: config.PROCESSED_HR_PREFIX,
    config.B2_NOISE_PREFIX: config.PROCESSED_NOISE_PREFIX,
}


def _parse_pdf(raw_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(raw_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _parse_docx(raw_bytes: bytes) -> str:
    doc = DocxReader(io.BytesIO(raw_bytes))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def _parse_pptx(raw_bytes: bytes) -> str:
    prs = Presentation(io.BytesIO(raw_bytes))
    lines: list[str] = []
    for slide in prs.slides:
        if slide.shapes.title is not None:
            lines.append(slide.shapes.title.text)
        for shape in slide.shapes:
            if shape.has_text_frame and shape != slide.shapes.title:
                lines.append(shape.text_frame.text)
    return "\n".join(lines)


_PARSERS = {".pdf": _parse_pdf, ".docx": _parse_docx, ".pptx": _parse_pptx}


def parse_b2_object(client: Any, bucket_name: str, key: str) -> str:
    """Download a B2 object and return its plain text, dispatching on extension.
    .txt decodes directly; other formats go through the matching parser."""
    ext = "." + key.rsplit(".", 1)[-1].lower() if "." in key else ""
    raw_bytes = client.get_object(Bucket=bucket_name, Key=key)["Body"].read()
    if ext == ".txt":
        return raw_bytes.decode("utf-8", errors="replace")
    parser = _PARSERS.get(ext)
    if parser is None:
        raise ValueError(f"No parser registered for file extension {ext!r} ({key})")
    return parser(raw_bytes)


def process_raw_to_json(bucket_name: str = config.B2_BUCKET_NAME) -> int:
    """Parse every raw file (any supported format) in Backblaze B2 and write it
    as a processed JSON record. Returns how many records were written.

    The record holds exactly what load_processed_documents_from_b2() reads back:
    source, policy_category, text, raw_b2_path.
    """
    client = get_b2_client()
    paginator = client.get_paginator("list_objects_v2")

    count = 0
    for raw_prefix, processed_prefix in _RAW_TO_PROCESSED.items():
        for page in paginator.paginate(Bucket=bucket_name, Prefix=raw_prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                filename = key.rsplit("/", 1)[-1]
                if "." not in filename:
                    continue

                text = parse_b2_object(client, bucket_name, key)
                record = {
                    "source": filename,
                    "policy_category": extract_policy_category(text),
                    "text": text,
                    "raw_b2_path": f"b2://{bucket_name}/{key}",
                }

                processed_name = filename.rsplit(".", 1)[0] + ".json"
                processed_key = f"{processed_prefix}{processed_name}"
                client.put_object(
                    Bucket=bucket_name,
                    Key=processed_key,
                    Body=json.dumps(record, indent=2).encode("utf-8"),
                    ContentType="application/json",
                )
                logger.info("  %s  ->  %s", key, processed_key)
                count += 1

    return count

from hr_policy_rag.assisstant.document_loader import extract_policy_category, get_b2_client

logger = logging.getLogger(__name__)

_RAW_TO_PROCESSED = {
    config.B2_HR_PREFIX: config.PROCESSED_HR_PREFIX,
    config.B2_NOISE_PREFIX: config.PROCESSED_NOISE_PREFIX,
}


def _parse_pdf(raw_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(raw_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _parse_docx(raw_bytes: bytes) -> str:
    doc = DocxReader(io.BytesIO(raw_bytes))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def _parse_pptx(raw_bytes: bytes) -> str:
    prs = Presentation(io.BytesIO(raw_bytes))
    lines: list[str] = []
    for slide in prs.slides:
        if slide.shapes.title is not None:
            lines.append(slide.shapes.title.text)
        for shape in slide.shapes:
            if shape.has_text_frame and shape != slide.shapes.title:
                lines.append(shape.text_frame.text)
    return "\n".join(lines)


_PARSERS = {".pdf": _parse_pdf, ".docx": _parse_docx, ".pptx": _parse_pptx}


def parse_b2_object(client: Any, bucket_name: str, key: str) -> str:
    """Download a B2 object and return its plain text, dispatching on extension.
    .txt decodes directly; other formats go through the matching parser."""
    ext = "." + key.rsplit(".", 1)[-1].lower() if "." in key else ""
    raw_bytes = client.get_object(Bucket=bucket_name, Key=key)["Body"].read()
    if ext == ".txt":
        return raw_bytes.decode("utf-8", errors="replace")
    parser = _PARSERS.get(ext)
    if parser is None:
        raise ValueError(f"No parser registered for file extension {ext!r} ({key})")
    return parser(raw_bytes)


def process_raw_to_json(bucket_name: str = config.B2_BUCKET_NAME) -> int:
    """Parse every raw file (any supported format) in Backblaze B2 and write it
    as a processed JSON record. Returns how many records were written.

    The record holds exactly what load_processed_documents_from_b2() reads back:
    source, policy_category, text, raw_b2_path.
    """
    client = get_b2_client()
    paginator = client.get_paginator("list_objects_v2")

    count = 0
    for raw_prefix, processed_prefix in _RAW_TO_PROCESSED.items():
        for page in paginator.paginate(Bucket=bucket_name, Prefix=raw_prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                filename = key.rsplit("/", 1)[-1]
                if "." not in filename:
                    continue

                text = parse_b2_object(client, bucket_name, key)
                record = {
                    "source": filename,
                    "policy_category": extract_policy_category(text),
                    "text": text,
                    "raw_b2_path": f"b2://{bucket_name}/{key}",
                }

                processed_name = filename.rsplit(".", 1)[0] + ".json"
                processed_key = f"{processed_prefix}{processed_name}"
                client.put_object(
                    Bucket=bucket_name,
                    Key=processed_key,
                    Body=json.dumps(record, indent=2).encode("utf-8"),
                    ContentType="application/json",
                )
                logger.info("  %s  ->  %s", key, processed_key)
                count += 1

    return count