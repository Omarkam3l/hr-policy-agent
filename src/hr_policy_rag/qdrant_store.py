"""Qdrant Cloud client and hybrid (dense + BM25 sparse) vector store setup.

Follows Qdrant's hybrid search guidelines (https://qdrant.tech/llms.txt):
- Named dense vector (COSINE distance) + sparse BM25 vector with IDF modifier.
- Keyword payload indexes created upfront for Qdrant Cloud strict mode.
- Seamless integration with `langchain_qdrant.QdrantVectorStore` in HYBRID mode.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient, models

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"
SPARSE_MODEL_NAME = "Qdrant/bm25"
DEFAULT_PAYLOAD_INDEX_FIELDS = ("metadata.source", "metadata.policy_category")


@dataclass(frozen=True)
class QdrantConfig:
    url: str
    api_key: str
    collection_name: str
    noisy_collection_name: str

    @classmethod
    def from_env(cls) -> QdrantConfig:
        load_dotenv()
        url = os.getenv("QDRANT_URL", "").strip()
        api_key = os.getenv("QDRANT_API_KEY", "").strip()
        if not url or "your-cluster-url" in url:
            raise ValueError("Set a valid QDRANT_URL in .env (from https://cloud.qdrant.io).")
        if not api_key or "your-qdrant-api-key" in api_key:
            raise ValueError("Set a valid QDRANT_API_KEY in .env (from https://cloud.qdrant.io).")
        return cls(
            url=url,
            api_key=api_key,
            collection_name=os.getenv("QDRANT_COLLECTION_NAME", "hr_policies"),
            noisy_collection_name=os.getenv(
                "QDRANT_NOISY_COLLECTION_NAME", "hr_policies_noisy_demo"
            ),
        )


def get_qdrant_client(config: QdrantConfig | None = None) -> QdrantClient:
    """Create a QdrantClient connected to Qdrant Cloud."""
    cfg = config or QdrantConfig.from_env()
    return QdrantClient(url=cfg.url, api_key=cfg.api_key)


def get_sparse_embeddings(model_name: str = SPARSE_MODEL_NAME) -> FastEmbedSparse:
    """Return the FastEmbed BM25 sparse embedding model for hybrid search."""
    return FastEmbedSparse(model_name=model_name)


def ensure_hybrid_collection(
    client: QdrantClient,
    collection_name: str,
    dense_vector_size: int,
    *,
    force_recreate: bool = False,
    payload_index_fields: tuple[str, ...] = DEFAULT_PAYLOAD_INDEX_FIELDS,
) -> bool:
    """Create a hybrid dense + BM25 sparse collection and keyword payload indexes.

    Returns True if a new collection was created, False if it already existed.
    """
    exists = client.collection_exists(collection_name)
    if exists and force_recreate:
        client.delete_collection(collection_name)
        exists = False

    created = False
    if not exists:
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=dense_vector_size,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
        created = True

    for field in payload_index_fields:
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

    return created


def get_vector_store(
    dense_embeddings: Embeddings,
    collection_name: str | None = None,
    *,
    client: QdrantClient | None = None,
    sparse_embeddings: FastEmbedSparse | None = None,
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID,
) -> QdrantVectorStore:
    """Build a LangChain QdrantVectorStore configured for hybrid dense + BM25 search."""
    cfg = QdrantConfig.from_env()
    qdrant_client = client or get_qdrant_client(cfg)
    target_collection = collection_name or cfg.collection_name

    return QdrantVectorStore(
        client=qdrant_client,
        collection_name=target_collection,
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings or get_sparse_embeddings(),
        retrieval_mode=retrieval_mode,
        vector_name=DENSE_VECTOR_NAME,
        sparse_vector_name=SPARSE_VECTOR_NAME,
    )


def verify_connection() -> list[str]:
    """Verify Qdrant Cloud credentials and return existing collection names."""
    client = get_qdrant_client()
    response = client.get_collections()
    return [c.name for c in response.collections]


if __name__ == "__main__":
    collections = verify_connection()
    print(f"Connected to Qdrant Cloud. Existing collections: {collections}")
