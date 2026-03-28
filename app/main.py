"""FastAPI application for TurboQuant semantic search."""

from __future__ import annotations

import pathlib
import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from app.compressor import compress_faiss_pq, compress_turboquant
from app.embedder import embed_texts
from app.models import (
    CompressionStats,
    DemoSearchRequest,
    DemoStatsResponse,
    EmbedAndCompressRequest,
    EmbedAndCompressResponse,
    MethodResult,
    RecompressRequest,
    SearchRequest,
    SearchResponse,
    SearchResult,
    StatsResponse,
)
from app.search_engine import (
    compute_recall,
    search_exact,
    search_faiss,
    search_turboquant,
)
from app.store import create_index, get_demo_index_id, get_index, update_compressed

app = FastAPI(title="TurboQuant Semantic Search", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Startup: load demo data ──────────────────────────────────────────

@app.on_event("startup")
async def startup_load_demo():
    from app.seed import load_and_benchmark
    stats = load_and_benchmark()
    app.state.demo_stats = stats


# ── Health ────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok"}


# ── Demo endpoints ───────────────────────────────────────────────────

@app.get("/demo-stats", response_model=DemoStatsResponse)
async def demo_stats():
    """Pre-computed benchmark stats. No API key needed."""
    stats = getattr(app.state, "demo_stats", None)
    if stats is None:
        raise HTTPException(404, "No demo data loaded. Run scripts/generate_seed_data.py first.")
    return stats


@app.post("/demo-search", response_model=SearchResponse)
async def demo_search(req: DemoSearchRequest):
    """Search the pre-loaded demo index."""
    demo_id = get_demo_index_id()
    if demo_id is None:
        raise HTTPException(404, "No demo index available")

    try:
        data = get_index(demo_id)
    except KeyError:
        raise HTTPException(404, "Demo index not found")

    # Embed query
    try:
        query_emb = await embed_texts([req.query], req.openai_api_key)
        query_vec = query_emb[0]
    except Exception as e:
        raise HTTPException(400, f"Query embedding failed: {e}")

    methods: list[MethodResult] = []

    # TurboQuant search
    tq_idx, tq_scores, tq_ms = search_turboquant(
        data.compressed, query_vec, req.top_k,
    )
    methods.append(MethodResult(
        method="turboquant",
        results=[
            SearchResult(text=data.texts[i], score=round(float(s), 4), rank=r + 1)
            for r, (i, s) in enumerate(zip(tq_idx, tq_scores))
        ],
        time_ms=round(tq_ms, 2),
    ))

    recall = None
    if req.compare:
        # Exact brute-force
        ex_idx, ex_scores, ex_ms = search_exact(
            data.embeddings, query_vec, req.top_k,
        )
        methods.append(MethodResult(
            method="exact",
            results=[
                SearchResult(text=data.texts[i], score=round(float(s), 4), rank=r + 1)
                for r, (i, s) in enumerate(zip(ex_idx, ex_scores))
            ],
            time_ms=round(ex_ms, 2),
        ))
        recall = round(compute_recall(tq_idx, ex_idx), 3)

        # FAISS PQ
        if data.faiss_index is not None:
            try:
                fa_idx, fa_scores, fa_ms = search_faiss(
                    data.faiss_index, query_vec, req.top_k,
                )
                methods.append(MethodResult(
                    method="faiss_pq",
                    results=[
                        SearchResult(text=data.texts[i], score=round(float(s), 4), rank=r + 1)
                        for r, (i, s) in enumerate(zip(fa_idx, fa_scores))
                    ],
                    time_ms=round(fa_ms, 2),
                ))
            except Exception:
                pass

    return SearchResponse(methods=methods, recall_at_k=recall)


# ── Original endpoints (custom documents) ────────────────────────────

@app.post("/embed-and-compress", response_model=EmbedAndCompressResponse)
async def embed_and_compress(req: EmbedAndCompressRequest):
    if not req.texts:
        raise HTTPException(400, "No texts provided")

    # Embed
    t0 = time.perf_counter()
    try:
        embeddings = await embed_texts(req.texts, req.openai_api_key)
    except Exception as e:
        raise HTTPException(400, f"Embedding failed: {e}")
    embed_ms = (time.perf_counter() - t0) * 1000

    # Compress with TurboQuant
    compressed, compress_ms = compress_turboquant(embeddings, bits=req.bits)

    # Also build FAISS PQ index for comparison (best effort)
    faiss_idx, _ = compress_faiss_pq(embeddings, bits=req.bits)

    # Store
    index_id = create_index(req.texts, embeddings, compressed, faiss_idx)

    stats = CompressionStats(
        raw_bytes=int(compressed.original_bytes),
        compressed_bytes=int(compressed.compressed_bytes),
        ratio=round(compressed.compression_ratio, 2),
        savings_pct=round(compressed.savings_pct, 1),
        time_ms=round(compress_ms, 1),
        num_docs=len(req.texts),
        dim=compressed.dim,
        bits=req.bits,
    )

    return EmbedAndCompressResponse(
        index_id=index_id,
        stats=stats,
        embed_time_ms=round(embed_ms, 1),
    )


@app.post("/search", response_model=SearchResponse)
async def search_endpoint(req: SearchRequest):
    try:
        data = get_index(req.index_id)
    except KeyError:
        raise HTTPException(404, f"Index '{req.index_id}' not found")

    # Embed query
    try:
        query_emb = await embed_texts([req.query], req.openai_api_key)
        query_vec = query_emb[0]
    except Exception as e:
        raise HTTPException(400, f"Query embedding failed: {e}")

    methods: list[MethodResult] = []

    # TurboQuant search
    tq_idx, tq_scores, tq_ms = search_turboquant(
        data.compressed, query_vec, req.top_k,
    )
    methods.append(MethodResult(
        method="turboquant",
        results=[
            SearchResult(text=data.texts[i], score=round(float(s), 4), rank=r + 1)
            for r, (i, s) in enumerate(zip(tq_idx, tq_scores))
        ],
        time_ms=round(tq_ms, 2),
    ))

    recall = None
    if req.compare:
        # Exact brute-force
        ex_idx, ex_scores, ex_ms = search_exact(
            data.embeddings, query_vec, req.top_k,
        )
        methods.append(MethodResult(
            method="exact",
            results=[
                SearchResult(text=data.texts[i], score=round(float(s), 4), rank=r + 1)
                for r, (i, s) in enumerate(zip(ex_idx, ex_scores))
            ],
            time_ms=round(ex_ms, 2),
        ))
        recall = round(compute_recall(tq_idx, ex_idx), 3)

        # FAISS PQ (if available)
        if data.faiss_index is not None:
            try:
                fa_idx, fa_scores, fa_ms = search_faiss(
                    data.faiss_index, query_vec, req.top_k,
                )
                methods.append(MethodResult(
                    method="faiss_pq",
                    results=[
                        SearchResult(text=data.texts[i], score=round(float(s), 4), rank=r + 1)
                        for r, (i, s) in enumerate(zip(fa_idx, fa_scores))
                    ],
                    time_ms=round(fa_ms, 2),
                ))
            except Exception:
                pass  # FAISS comparison is best-effort

    return SearchResponse(methods=methods, recall_at_k=recall)


@app.post("/recompress")
async def recompress(req: RecompressRequest):
    """Re-compress existing embeddings at a different bit-width."""
    try:
        data = get_index(req.index_id)
    except KeyError:
        raise HTTPException(404, f"Index '{req.index_id}' not found")

    compressed, compress_ms = compress_turboquant(data.embeddings, bits=req.bits)
    update_compressed(req.index_id, compressed)

    return CompressionStats(
        raw_bytes=int(compressed.original_bytes),
        compressed_bytes=int(compressed.compressed_bytes),
        ratio=round(compressed.compression_ratio, 2),
        savings_pct=round(compressed.savings_pct, 1),
        time_ms=round(compress_ms, 1),
        num_docs=compressed.n_vectors,
        dim=compressed.dim,
        bits=req.bits,
    )


@app.get("/stats/{index_id}", response_model=StatsResponse)
async def get_stats(index_id: str):
    try:
        data = get_index(index_id)
    except KeyError:
        raise HTTPException(404, f"Index '{index_id}' not found")

    c = data.compressed
    return StatsResponse(
        num_vectors=c.n_vectors,
        dim=c.dim,
        bits=c.bits,
        raw_bytes=int(c.original_bytes),
        compressed_bytes=int(c.compressed_bytes),
        ratio=round(c.compression_ratio, 2),
        savings_pct=round(c.savings_pct, 1),
    )


# ── Serve frontend build if it exists ────────────────────────────────

_frontend_dist = pathlib.Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _frontend_dist.is_dir():
    app.mount("/assets", StaticFiles(directory=_frontend_dist / "assets"), name="static")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        """Serve the React SPA for any non-API route."""
        file = _frontend_dist / full_path
        if file.is_file():
            return FileResponse(file)
        return FileResponse(_frontend_dist / "index.html")
