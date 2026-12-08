"""09 · ingest — the one place documents get loaded into Qdrant.
Orchestrates steps 04–08:

    local data/raw/ files (hr-policies + other-data)
        -> Backblaze B2  raw/hr-policies/   +  raw/other-data/   (upload)
        -> Backblaze B2  processed/...      (pdf/docx/pptx parsed to JSON, once — 05)
        -> chunk (06) -> embed (07) -> Qdrant Cloud collections (08)

Idempotent by default: a Qdrant collection that already has points in it is
left alone. Pass --force (or force=True) to rebuild it from scratch.
"""

from __future__ import annotations

import argparse
import logging

from hr_policy_rag.assisstant import config
from hr_policy_rag.assisstant.document_loader import (
    load_documents_from_b2,
    load_processed_documents_from_b2,
    upload_raw_directory_to_b2,
)
from hr_policy_rag.assisstant.logging_config import configure_logging
from hr_policy_rag.assisstant.processor import process_raw_to_json
from hr_policy_rag.assisstant.splitter import split_into_chunks
from hr_policy_rag.assisstant.vector_store import build_vector_store, collection_exists

logger = logging.getLogger(__name__)


def upload_corpus_to_b2() -> int:
    """Push local `data/raw/` files (hr-policies + other-data) to the B2 raw zone.
    Overwrites in place so B2 stays in sync with the repo."""
    count = upload_raw_directory_to_b2(
        local_dir=config.DATA_DIR,
        bucket_name=config.B2_BUCKET_NAME,
    )
    logger.info("Uploaded %d file(s) -> b2://%s/raw/", count, config.B2_BUCKET_NAME)
    return count


def ingest_hr_policies(force: bool = False) -> None:
    """The clean HR-only collection the app connects to."""
    name = config.QDRANT_COLLECTION_NAME
    if collection_exists(name) and not force:
        logger.info("Collection '%s' already populated — skipping (use --force to rebuild).", name)
        return

    documents = load_documents_from_b2()
    if not documents:
        raise RuntimeError(
            f"No HR policy .txt documents found in b2://{config.B2_BUCKET_NAME}/{config.B2_HR_PREFIX}."
        )

    chunks = split_into_chunks(documents)
    build_vector_store(chunks, collection_name=name, hybrid=True, force_recreate=force)
    logger.info("Ingested %d HR document(s) -> %d chunk(s) into '%s'.", len(documents), len(chunks), name)


def ingest_noisy_corpus(force: bool = False) -> None:
    """The mixed HR + noise collection — built alongside the clean one so a
    later stage can test retrieval against real cross-domain noise.

    Raw pdf/docx/pptx are parsed into the processed JSON zone first —
    always on force=True, otherwise only when that zone is still empty."""
    name = config.QDRANT_NOISY_COLLECTION_NAME
    if collection_exists(name) and not force:
        logger.info("Collection '%s' already populated — skipping (use --force to rebuild).", name)
        return

    if force:
        logger.info("Parsing raw files into the processed/ zone...")
        process_raw_to_json()

    documents = load_processed_documents_from_b2()
    if not documents:
        logger.info("Processed zone is empty — parsing raw files...")
        process_raw_to_json()
        documents = load_processed_documents_from_b2()

    if not documents:
        raise RuntimeError(
            f"Still no processed documents after parsing — check b2://{config.B2_BUCKET_NAME}/raw/."
        )

    chunks = split_into_chunks(documents)
    build_vector_store(chunks, collection_name=name, hybrid=True, force_recreate=force)
    logger.info(
        "Ingested %d document(s) (HR + noise) -> %d chunk(s) into '%s'.",
        len(documents),
        len(chunks),
        name,
    )


def run_ingestion(
    force: bool = False,
    hr: bool = True,
    noisy: bool = True,
    upload: bool = True,
) -> None:
    config.validate_config(
        (
            "JINA_API_KEY",
            "QDRANT_URL",
            "QDRANT_API_KEY",
            "B2_KEY_ID",
            "B2_APPLICATION_KEY",
            "B2_BUCKET_NAME",
            "B2_ENDPOINT_URL",
        )
    )
    if upload:
        upload_corpus_to_b2()
    if hr:
        ingest_hr_policies(force=force)
    if noisy:
        ingest_noisy_corpus(force=force)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest HR policy corpus into Backblaze B2 and Qdrant Cloud.")
    parser.add_argument("--force", action="store_true", help="Re-parse and rebuild existing Qdrant collections.")
    parser.add_argument("--no-upload", action="store_true", help="Skip uploading local data/raw/ to Backblaze B2.")
    parser.add_argument("--hr-only", action="store_true", help="Only build the clean HR policies collection.")
    parser.add_argument("--noisy-only", action="store_true", help="Only build the noisy HR + other-data collection.")
    args = parser.parse_args()

    configure_logging()
    run_ingestion(
        force=args.force,
        hr=not args.noisy_only,
        noisy=not args.hr_only,
        upload=not args.no_upload,
    )


if __name__ == "__main__":
    main()
