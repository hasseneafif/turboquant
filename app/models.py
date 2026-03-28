"""Pydantic models for request/response schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


# ── Requests ──────────────────────────────────────────────────────────

class EmbedAndCompressRequest(BaseModel):
    texts: list[str]
    bits: int = Field(default=4, ge=2, le=4)
    openai_api_key: str


class SearchRequest(BaseModel):
    query: str
    index_id: str
    top_k: int = Field(default=10, ge=1, le=100)
    openai_api_key: str
    compare: bool = Field(default=True, description="Run comparison against exact + FAISS PQ")


class RecompressRequest(BaseModel):
    index_id: str
    bits: int = Field(ge=2, le=4)


class DemoSearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=10, ge=1, le=100)
    openai_api_key: str
    compare: bool = True


# ── Responses ─────────────────────────────────────────────────────────

class CompressionStats(BaseModel):
    raw_bytes: int
    compressed_bytes: int
    ratio: float
    savings_pct: float
    time_ms: float
    num_docs: int
    dim: int
    bits: int


class EmbedAndCompressResponse(BaseModel):
    index_id: str
    stats: CompressionStats
    embed_time_ms: float


class SearchResult(BaseModel):
    text: str
    score: float
    rank: int


class MethodResult(BaseModel):
    method: str
    results: list[SearchResult]
    time_ms: float


class SearchResponse(BaseModel):
    methods: list[MethodResult]
    recall_at_k: float | None = None


class StatsResponse(BaseModel):
    num_vectors: int
    dim: int
    bits: int
    raw_bytes: int
    compressed_bytes: int
    ratio: float
    savings_pct: float


# ── Demo / Benchmark ──────────────────────────────────────────────────

class BitWidthBenchmark(BaseModel):
    bits: int
    tq_compressed_bytes: int
    tq_ratio: float
    tq_savings_pct: float
    tq_compress_time_ms: float
    faiss_compressed_bytes: int
    faiss_ratio: float
    faiss_compress_time_ms: float
    tq_recall_at_10: float
    tq_recall_at_50: float
    faiss_recall_at_10: float
    faiss_recall_at_50: float
    tq_search_time_ms: float
    faiss_search_time_ms: float
    exact_search_time_ms: float


class DemoStatsResponse(BaseModel):
    num_vectors: int
    dim: int
    raw_bytes: int
    benchmarks: list[BitWidthBenchmark]
    demo_index_id: str
