"""04 · document_loader — read documents out of Backblaze B2 (S3-compatible).

Two readers, plus shared B2 client + raw upload helper:
  get_b2_client()                      — configured boto3 S3 client for Backblaze B2
  load_documents_from_b2()             — raw .txt HR policies (raw zone)
  load_processed_documents_from_b2()   — parsed JSON records (processed zone),
                                         written by processor.py (05)
  upload_raw_directory_to_b2()         — sync local data/raw/ tree into B2 raw zone

Binary formats (.pdf/.docx/.pptx) are parsed in processor.py, not here —
this file only loads text that is already text.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config
from langchain_core.documents import Document

from hr_policy_rag.assisstant import config

logger = logging.getLogger(__name__)

RAW_SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx", ".pptx"}


def get_b2_client() -> Any:
    """Create a boto3 S3-compatible client for Backblaze B2."""
    config.validate_config(("B2_KEY_ID", "B2_APPLICATION_KEY", "B2_BUCKET_NAME", "B2_ENDPOINT_URL"))
    return boto3.client(
        "s3",
        endpoint_url=config.B2_ENDPOINT_URL,
        aws_access_key_id=config.B2_KEY_ID,
        aws_secret_access_key=config.B2_APPLICATION_KEY,
        config=Config(
            signature_version="s3v4",
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )


_CATEGORY_RE = re.compile(r"(?:policy\s+)?category\s*:\s*([^|\r\n]+)", re.IGNORECASE)


def extract_policy_category(text: str) -> str:
    """Extract the policy category from the top 5 lines of a document.

    Supports both standalone lines (`Policy Category: X` / `Category: X`) and
    pipe-delimited headers (`Policy ID: HR-POL-001 | Category: annual_leave | ...`).
    Non-HR noise docs have no Category header and return 'Unknown'.
    Shared with processor.py (05)."""
    for line in text.splitlines()[:5]:
        match = _CATEGORY_RE.search(line)
        if match:
            return match.group(1).strip()
    return "Unknown"


def upload_raw_directory_to_b2(
    local_dir: Path = config.DATA_DIR,
    bucket_name: str = config.B2_BUCKET_NAME,
) -> int:
    """Upload local `data/raw/` files to Backblaze B2 under `raw/`."""
    client = get_b2_client()
    count = 0
    for file_path in sorted(local_dir.rglob("*")):
        if not file_path.is_file() or file_path.suffix.lower() not in RAW_SUPPORTED_EXTENSIONS:
            continue
        rel_path = file_path.relative_to(local_dir).as_posix()
        key = f"raw/{rel_path}"
        client.upload_file(str(file_path), bucket_name, key)
        logger.info("  uploaded %s -> b2://%s/%s", rel_path, bucket_name, key)
        count += 1
    return count


def load_documents_from_b2(
    bucket_name: str = config.B2_BUCKET_NAME,
    prefix: str = config.B2_HR_PREFIX,
) -> list[Document]:
    """List and download every .txt file under the given B2 prefix,
    returning one LangChain Document per file with source + policy_category metadata."""
    client = get_b2_client()
    paginator = client.get_paginator("list_objects_v2")

    documents: list[Document] = []
    for page in paginator.paginate(Bucket=bucket_name, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if not key.endswith(".txt"):
                continue
            raw_bytes = client.get_object(Bucket=bucket_name, Key=key)["Body"].read()
            text = raw_bytes.decode("utf-8", errors="replace")
            filename = key.rsplit("/", 1)[-1]
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": filename,
                        "policy_category": extract_policy_category(text),
                        "b2_path": f"b2://{bucket_name}/{key}",
                    },
                )
            )
    return documents


def load_processed_documents_from_b2(
    bucket_name: str = config.B2_BUCKET_NAME,
    prefixes: tuple[str, ...] = (config.PROCESSED_HR_PREFIX, config.PROCESSED_NOISE_PREFIX),
) -> list[Document]:
    """Read the processed zone (JSON records written by processor.py) from B2
    and return LangChain Documents. No parsing here — just reading already-parsed
    text out of JSON. This is what the ingestion pipeline calls."""
    client = get_b2_client()
    paginator = client.get_paginator("list_objects_v2")

    documents: list[Document] = []
    for prefix in prefixes:
        for page in paginator.paginate(Bucket=bucket_name, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if not key.endswith(".json"):
                    continue
                raw_bytes = client.get_object(Bucket=bucket_name, Key=key)["Body"].read()
                record = json.loads(raw_bytes.decode("utf-8"))
                documents.append(
                    Document(
                        page_content=record["text"],
                        metadata={
                            "source": record["source"],
                            "policy_category": record["policy_category"],
                            "b2_path": record["raw_b2_path"],
                        },
                    )
                )
    return documents
