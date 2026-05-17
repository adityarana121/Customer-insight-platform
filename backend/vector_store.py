import logging
from typing import Optional
import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer
from config import settings

logger = logging.getLogger(__name__)

_client = None
_collection = None
_embedder = None

import threading
_embedder_lock = threading.Lock()
_collection_lock = threading.Lock()

def _get_embedder():
    global _embedder
    if _embedder is None:
        with _embedder_lock:
            if _embedder is None:   # double-checked
                _embedder = SentenceTransformer(settings.embedding_model)
    return _embedder

def _get_collection():
    global _client, _collection
    if _collection is None:
        with _collection_lock:
            if _collection is None:  # double-checked
                _client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
                _collection = _client.get_or_create_collection(
                    name="support_tickets",
                    metadata={"hnsw:space": "cosine"},
                )
    return _collection

def _get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(settings.embedding_model)
    return _embedder


def _get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
        )
        _collection = _client.get_or_create_collection(
            name="support_tickets",
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def upsert_ticket(ticket_id: str, message: str, metadata: dict):
    try:
        col = _get_collection()
        embedder = _get_embedder()
        embedding = embedder.encode(message).tolist()
        # Ensure all metadata values are strings/numbers (ChromaDB requirement)
        safe_meta = {k: str(v) if v is not None else "" for k, v in metadata.items()}
        col.upsert(
            ids=[ticket_id],
            embeddings=[embedding],
            documents=[message],
            metadatas=[safe_meta],
        )
    except Exception as e:
        logger.error(f"ChromaDB upsert failed: {e}")


def query_similar(message: str, n_results: int = 5, only_resolved: bool = True) -> list:
    try:
        col = _get_collection()
        embedder = _get_embedder()
        embedding = embedder.encode(message).tolist()

        where = {"resolution_status": "resolved"} if only_resolved else None
        kwargs = {
            "query_embeddings": [embedding],
            "n_results": min(n_results, col.count() or 1),
            "include": ["documents", "metadatas", "distances"],
        }
        if where and col.count() > 0:
            kwargs["where"] = where

        results = col.query(**kwargs)
        tickets = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            if dist < 1.5:  # Cosine distance threshold
                tickets.append({"message": doc, **meta, "distance": dist})
        return tickets
    except Exception as e:
        logger.error(f"ChromaDB query failed: {e}")
        return []