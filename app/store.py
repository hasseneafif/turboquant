"""In-memory storage for compressed indices and raw embeddings."""

from __future__ import annotations

import dataclasses
import uuid

import numpy as np

from turboquant.types import CompressedVectors


@dataclasses.dataclass
class IndexData:
    texts: list[str]
    embeddings: np.ndarray               # float32, (n, dim) — kept for comparison mode
    compressed: CompressedVectors
    faiss_index: object | None = None     # optional faiss.Index for comparison


_store: dict[str, IndexData] = {}
_demo_index_id: str | None = None


def create_index(
    texts: list[str],
    embeddings: np.ndarray,
    compressed: CompressedVectors,
    faiss_index: object | None = None,
) -> str:
    index_id = uuid.uuid4().hex[:12]
    _store[index_id] = IndexData(
        texts=texts,
        embeddings=embeddings,
        compressed=compressed,
        faiss_index=faiss_index,
    )
    return index_id


def create_index_with_id(
    index_id: str,
    texts: list[str],
    embeddings: np.ndarray,
    compressed: CompressedVectors,
    faiss_index: object | None = None,
) -> str:
    """Create an index with a specific ID (used for the demo index)."""
    _store[index_id] = IndexData(
        texts=texts,
        embeddings=embeddings,
        compressed=compressed,
        faiss_index=faiss_index,
    )
    return index_id


def get_index(index_id: str) -> IndexData:
    if index_id not in _store:
        raise KeyError(f"Index '{index_id}' not found")
    return _store[index_id]


def update_compressed(index_id: str, compressed: CompressedVectors) -> None:
    data = get_index(index_id)
    data.compressed = compressed


def set_demo_index_id(index_id: str) -> None:
    global _demo_index_id
    _demo_index_id = index_id


def get_demo_index_id() -> str | None:
    return _demo_index_id


def list_indices() -> list[str]:
    return list(_store.keys())


def delete_index(index_id: str) -> None:
    _store.pop(index_id, None)
