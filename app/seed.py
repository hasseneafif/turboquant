"""Load seed embeddings and pre-compute benchmarks for the demo."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from app.compressor import compress_faiss_pq, compress_turboquant, faiss_memory_bytes
from app.models import BitWidthBenchmark, DemoStatsResponse
from app.search_engine import compute_recall, search_exact, search_faiss, search_turboquant
from app.store import create_index_with_id, set_demo_index_id

SEED_NPZ_PATH = Path(__file__).resolve().parent.parent / "data" / "seed_embeddings.npz"
SEED_JSON_PATH = Path(__file__).resolve().parent.parent / "seed_data.json"
BENCHMARK_CACHE_PATH = Path(__file__).resolve().parent.parent / "data" / "demo_benchmarks.json"
DEMO_INDEX_ID = "demo"
NUM_SAMPLE_QUERIES = 50


def _load_seed_data() -> tuple[list[str], np.ndarray]:
    """Load seed data from .npz (fast) or .json (portable) fallback."""
    if SEED_NPZ_PATH.exists():
        print(f"[seed] Loading from {SEED_NPZ_PATH}...")
        data = np.load(str(SEED_NPZ_PATH), allow_pickle=True)
        texts = data["texts"].tolist()
        embeddings = data["embeddings"].astype(np.float32)
    else:
        print(f"[seed] Loading from {SEED_JSON_PATH} (JSON fallback)...")
        raw = json.loads(SEED_JSON_PATH.read_text(encoding="utf-8"))
        texts = raw["texts"]
        embeddings = np.array(raw["embeddings"], dtype=np.float32)
        # Convert JSON to .npz for faster subsequent loads
        SEED_NPZ_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(SEED_NPZ_PATH), texts=np.array(texts, dtype=object), embeddings=embeddings)
        print(f"[seed] Converted JSON to npz at {SEED_NPZ_PATH}")
    n, dim = embeddings.shape
    print(f"[seed] Loaded {n} vectors, dim={dim}, {embeddings.nbytes / 1024 / 1024:.1f} MB")
    return texts, embeddings


def _run_recall_benchmark(
    embeddings: np.ndarray,
    compressed,
    faiss_index,
    top_ks: list[int],
    n_queries: int,
    seed: int = 123,
) -> dict[str, dict[int, float]]:
    """Run sample queries and measure recall + timing for each method."""
    rng = np.random.RandomState(seed)
    n = embeddings.shape[0]
    query_indices = rng.choice(n, size=min(n_queries, n), replace=False)

    results: dict[str, dict[int, list[float]]] = {
        "tq_recall": {k: [] for k in top_ks},
        "faiss_recall": {k: [] for k in top_ks},
        "tq_time": {k: [] for k in top_ks},
        "faiss_time": {k: [] for k in top_ks},
        "exact_time": {k: [] for k in top_ks},
    }

    max_k = max(top_ks)

    for qi in query_indices:
        query_vec = embeddings[qi]

        # Exact (ground truth)
        ex_idx, _, ex_ms = search_exact(embeddings, query_vec, max_k)

        # TurboQuant
        tq_idx, _, tq_ms = search_turboquant(compressed, query_vec, max_k)

        # FAISS PQ
        fa_idx, fa_ms = None, 0.0
        if faiss_index is not None:
            try:
                fa_idx, _, fa_ms = search_faiss(faiss_index, query_vec, max_k)
            except Exception:
                pass

        for k in top_ks:
            ex_k = ex_idx[:k]
            tq_k = tq_idx[:k]
            results["tq_recall"][k].append(compute_recall(tq_k, ex_k))
            results["tq_time"][k].append(tq_ms)
            results["exact_time"][k].append(ex_ms)

            if fa_idx is not None:
                fa_k = fa_idx[:k]
                results["faiss_recall"][k].append(compute_recall(fa_k, ex_k))
                results["faiss_time"][k].append(fa_ms)
            else:
                results["faiss_recall"][k].append(0.0)
                results["faiss_time"][k].append(0.0)

    # Average everything
    averaged: dict[str, dict[int, float]] = {}
    for key, k_dict in results.items():
        averaged[key] = {k: float(np.mean(vals)) if vals else 0.0 for k, vals in k_dict.items()}
    return averaged


def load_and_benchmark() -> DemoStatsResponse | None:
    """Load seed data, benchmark all bit-widths, store demo index."""
    # Find seed data: prefer .npz (fast), fall back to .json (portable)
    if not SEED_NPZ_PATH.exists() and not SEED_JSON_PATH.exists():
        print(f"[seed] No seed data found — skipping demo pre-load")
        print(f"[seed]   Checked: {SEED_NPZ_PATH}")
        print(f"[seed]   Checked: {SEED_JSON_PATH}")
        return None

    # Check for cached benchmarks
    if BENCHMARK_CACHE_PATH.exists():
        print("[seed] Loading cached benchmarks...")
        try:
            cached = json.loads(BENCHMARK_CACHE_PATH.read_text())
            response = DemoStatsResponse(**cached["response"])

            # Still need to load data and create the demo index
            texts, embeddings = _load_seed_data()

            compressed, _ = compress_turboquant(embeddings, bits=4)
            faiss_idx, _ = compress_faiss_pq(embeddings, bits=4)
            create_index_with_id(DEMO_INDEX_ID, texts, embeddings, compressed, faiss_idx)
            set_demo_index_id(DEMO_INDEX_ID)

            print(f"[seed] Demo index created with {len(texts)} vectors (from cache)")
            return response
        except Exception as e:
            print(f"[seed] Cache load failed ({e}), re-benchmarking...")

    t0 = time.perf_counter()
    texts, embeddings = _load_seed_data()
    n, dim = embeddings.shape
    raw_bytes = embeddings.nbytes
    print(f"[seed] Loaded {n} vectors, dim={dim}, {raw_bytes / 1024 / 1024:.1f} MB "
          f"in {(time.perf_counter() - t0) * 1000:.0f}ms")

    benchmarks: list[BitWidthBenchmark] = []
    demo_compressed = None
    demo_faiss = None

    for bits in [2, 3, 4]:
        print(f"[seed] Benchmarking {bits}-bit...")

        # TurboQuant compression
        compressed, tq_compress_ms = compress_turboquant(embeddings, bits=bits)
        tq_bytes = int(compressed.compressed_bytes)
        tq_ratio = round(compressed.compression_ratio, 2)
        tq_savings = round(compressed.savings_pct, 1)

        # FAISS PQ compression
        faiss_idx, faiss_compress_ms = compress_faiss_pq(embeddings, bits=bits)
        faiss_bytes = faiss_memory_bytes(faiss_idx, dim) if faiss_idx else 0
        faiss_ratio = round(raw_bytes / faiss_bytes, 2) if faiss_bytes > 0 else 0.0

        # Recall benchmark
        print(f"[seed]   Running {NUM_SAMPLE_QUERIES} sample queries...")
        avg = _run_recall_benchmark(
            embeddings, compressed, faiss_idx,
            top_ks=[10, 50], n_queries=NUM_SAMPLE_QUERIES,
        )

        bm = BitWidthBenchmark(
            bits=bits,
            tq_compressed_bytes=tq_bytes,
            tq_ratio=tq_ratio,
            tq_savings_pct=tq_savings,
            tq_compress_time_ms=round(tq_compress_ms, 1),
            faiss_compressed_bytes=faiss_bytes,
            faiss_ratio=faiss_ratio,
            faiss_compress_time_ms=round(faiss_compress_ms, 1),
            tq_recall_at_10=round(avg["tq_recall"][10], 4),
            tq_recall_at_50=round(avg["tq_recall"][50], 4),
            faiss_recall_at_10=round(avg["faiss_recall"][10], 4),
            faiss_recall_at_50=round(avg["faiss_recall"][50], 4),
            tq_search_time_ms=round(avg["tq_time"][10], 2),
            faiss_search_time_ms=round(avg["faiss_time"][10], 2),
            exact_search_time_ms=round(avg["exact_time"][10], 2),
        )
        benchmarks.append(bm)
        print(f"[seed]   {bits}-bit: TQ recall@10={bm.tq_recall_at_10:.1%}, "
              f"FAISS recall@10={bm.faiss_recall_at_10:.1%}, "
              f"TQ ratio={tq_ratio}x, TQ compress={tq_compress_ms:.0f}ms")

        # Keep 4-bit for the demo index
        if bits == 4:
            demo_compressed = compressed
            demo_faiss = faiss_idx

    # Create the demo index with 4-bit compression
    create_index_with_id(DEMO_INDEX_ID, texts, embeddings, demo_compressed, demo_faiss)
    set_demo_index_id(DEMO_INDEX_ID)

    response = DemoStatsResponse(
        num_vectors=n,
        dim=dim,
        raw_bytes=raw_bytes,
        benchmarks=benchmarks,
        demo_index_id=DEMO_INDEX_ID,
    )

    # Cache benchmarks for fast subsequent startups
    try:
        BENCHMARK_CACHE_PATH.write_text(json.dumps({"response": response.model_dump()}, indent=2))
        print(f"[seed] Benchmarks cached to {BENCHMARK_CACHE_PATH}")
    except Exception as e:
        print(f"[seed] Failed to cache benchmarks: {e}")

    elapsed = time.perf_counter() - t0
    print(f"[seed] Done in {elapsed:.1f}s — demo index '{DEMO_INDEX_ID}' ready")
    return response
