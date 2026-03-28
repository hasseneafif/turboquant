# TurboQuant Semantic Search

A full-stack demo showcasing **TurboQuant** (Google's ICLR 2026 data-oblivious vector quantization algorithm) with a side-by-side comparison against FAISS Product Quantization and exact brute-force search.


![TurboQuant](https://i.imgur.com/N5KtB4S.png)


The core `turboquant/` library is a **faithful, from-scratch implementation** of the paper ([arXiv:2504.19874](https://arxiv.org/abs/2504.19874)) — including the QJL residual correction stage that existing community packages omit entirely.

---

## What It Does

- **Pre-loads 5,000 embeddings** at startup with pre-computed benchmarks across 2/3/4-bit compression
- **Hero dashboard** shows compression ratios, recall curves, and speed comparisons — no API key needed
- **Interactive search** against the demo corpus (API key only needed to embed your query)
- **Custom documents** — embed and compress your own texts on top of the demo data
- **Three-way comparison**: TurboQuant vs FAISS PQ vs exact brute-force, with recall metrics and rank divergence indicators

---

## Why Build This From Scratch?

We audited the existing `turboquant-vectors` community package (v0.3.0) and found significant deviations from the paper:

| Component | Paper Requires | Community Package | This Implementation |
|---|---|---|---|
| Lloyd-Max codebook | Beta(d/2-1/2, d/2-1/2) | Gaussian approximation | **Exact Beta distribution via scipy** |
| QJL 1-bit residual correction | Core novelty of the paper | **Missing entirely** | **Full implementation** with unbiased estimator |
| Asymmetric search | QJL-corrected inner products | Decompress + brute-force cosine | **Asymmetric with QJL correction** |
| Bit-packing | Required for honest memory stats | Reported but stored as uint8 | **Actually packed in memory** |

The QJL (Quantized Johnson-Lindenstrauss) correction is the main theoretical contribution of TurboQuant — it eliminates the systematic bias in inner product estimation that MSE-optimal quantizers introduce. Without it, you're just running PolarQuant under a different name.

---

## Project Structure

```
├── turboquant/             # Reusable core library (numpy + scipy only)
│   ├── __init__.py         # Public API: compress, search, CompressedVectors
│   ├── types.py            # CompressedVectors dataclass with save/load
│   ├── rotation.py         # Haar-random orthogonal rotation (QR of Gaussian)
│   ├── codebook.py         # Lloyd-Max quantizer for Beta distribution
│   ├── qjl.py              # QJL 1-bit residual correction
│   ├── compress.py         # Full pipeline: PolarQuant + QJL
│   ├── search.py           # Asymmetric search + brute-force baseline
│   ├── packing.py          # Bit-packing (1-8 bit indices + sign bits)
│   └── pyproject.toml      # Standalone installable package
│
├── app/                    # FastAPI backend
│   ├── main.py             # API routes, startup benchmark loader, SPA serving
│   ├── seed.py             # Loads seed_data.json, runs benchmarks on startup
│   ├── embedder.py         # OpenAI text-embedding-3-small
│   ├── compressor.py       # TurboQuant + FAISS PQ wrappers
│   ├── search_engine.py    # Multi-method search + recall computation
│   ├── store.py            # In-memory index storage with demo index support
│   └── models.py           # Pydantic request/response schemas
│
├── frontend/               # React + Vite + Tailwind v4
│   └── src/
│       ├── App.tsx          # Three-section layout: hero → search → custom docs
│       ├── api.ts           # Typed API client with demo + custom endpoints
│       └── components/
│           ├── BenchmarkDashboard.tsx  # Hero visualization with charts
│           ├── ApiKeyInput.tsx
│           ├── DocumentInput.tsx
│           ├── CompressionDashboard.tsx
│           ├── SearchInterface.tsx
│           └── ResultsView.tsx
│
├── scripts/
│   └── generate_seed_data.py  # One-time script to generate seed embeddings
│
├── data/                   # Generated at runtime (gitignored)
│   ├── seed_embeddings.npz # Binary embeddings (auto-converted from JSON)
│   └── demo_benchmarks.json # Cached benchmark results
│
├── seed_data.json          # 5K texts + embeddings (generate with script)
├── requirements.txt
└── run.py                  # One-command launcher
```

---

## Quick Start

### Prerequisites

- Python 3.10+
- Node.js 18+
- An OpenAI API key (for generating seed data and search queries)

### 1. Install Dependencies

```bash
# Python
pip install -r requirements.txt
pip install faiss-cpu  # optional, for FAISS PQ comparison

# Frontend
cd frontend && npm install && npm run build && cd ..
```

### 2. Generate Seed Data (one-time)

```bash
python scripts/generate_seed_data.py --api-key sk-your-key-here
```

This generates 5,000 diverse sentences across 19 domains, embeds them with `text-embedding-3-small`, and saves:
- `data/seed_embeddings.npz` — fast binary format for the backend
- `seed_data.json` — portable JSON in project root

Cost: ~$0.10 in OpenAI API calls.

### 3. Run

```bash
python run.py
```

Open [http://localhost:8000](http://localhost:8000). The benchmark dashboard loads immediately — no API key needed to browse. Enter your OpenAI key to search.

### Development Mode

```bash
# Terminal 1: Backend (auto-reloads)
python -m uvicorn app.main:app --reload --port 8000

# Terminal 2: Frontend (hot reload, proxies /api to backend)
cd frontend && npm run dev
```

---

## Using the Core Library Standalone

The `turboquant/` package has no dependency on the web app. Use it in any project:

```python
import numpy as np
from turboquant import compress, search, brute_force_search, CompressedVectors

# Compress embeddings (any float32 matrix)
embeddings = np.random.randn(1000, 1536).astype(np.float32)
compressed = compress(embeddings, bits=4, seed=42)

print(f"Compression: {compressed.compression_ratio:.1f}x")
print(f"Original: {compressed.original_bytes:,} bytes")
print(f"Compressed: {compressed.compressed_bytes:,} bytes")

# Search
query = np.random.randn(1536).astype(np.float32)
indices, scores = search(compressed, query, top_k=10)

# Compare against exact brute-force
exact_idx, exact_scores = brute_force_search(embeddings, query, top_k=10)
recall = len(set(indices.tolist()) & set(exact_idx.tolist())) / 10
print(f"Recall@10: {recall:.0%}")

# Save and load
compressed.save("my_index.npz")
loaded = CompressedVectors.load("my_index.npz")
```

### Stateful Compressor

For batch-indexing scenarios where you want to amortize setup costs:

```python
from turboquant import TurboQuantCompressor

compressor = TurboQuantCompressor(dim=1536, bits=4, seed=42)

# Pre-computes rotation matrix, codebook, and QJL projection once
batch1 = compressor.compress(embeddings[:500])
batch2 = compressor.compress(embeddings[500:])
```

### Parameters

| Parameter | Default | Description |
|---|---|---|
| `bits` | `4` | Total bits per coordinate (2, 3, or 4). PolarQuant uses `bits-1`, QJL uses 1. |
| `seed` | `42` | Random seed for rotation matrix and QJL projection. |
| `qjl_dim` | `dim` | QJL projection dimension. Reduce for speed/memory tradeoff. |

---

## How It Works

TurboQuant compresses vectors in two stages:

### Stage 1: PolarQuant (b-1 bits per coordinate)

1. **Extract norm** — store `||x||` separately (float32)
2. **Normalize** — `x_hat = x / ||x||`
3. **Random rotation** — multiply by a fixed Haar-random orthogonal matrix (QR decomposition of a Gaussian matrix). After rotation, each coordinate follows a predictable `Beta(d/2 - 1/2, d/2 - 1/2)` distribution — regardless of the input data.
4. **Scalar quantization** — apply Lloyd-Max optimal centroids (precomputed for the Beta distribution) independently to each coordinate.

### Stage 2: QJL — 1-bit Residual Correction

1. **Compute residual** — `r = rotated - reconstructed`
2. **Random projection** — project through a Gaussian matrix `G`
3. **Store sign bits** — only keep `sign(G @ r)`, one bit each
4. **Store residual norms** — needed for the unbiased estimator

At search time, the QJL signs provide an additive correction to the inner product estimate, creating an **unbiased estimator** that eliminates the systematic bias MSE-optimal quantizers introduce.

---

## Benchmark Results (5,000 OpenAI embeddings, dim=1536)

| Bits | TQ Ratio | TQ Recall@10 | FAISS Recall@10 | TQ Compress | FAISS Train+Compress |
|---|---|---|---|---|---|
| 2-bit | **15.7x** | 88.6% | 97.0% | 2.3s | 4.2s |
| 3-bit | **10.5x** | 88.6% | 96.0% | 2.4s | 6.9s |
| 4-bit | **7.9x** | 90.6% | 99.8% | 3.3s | 8.6s |

TurboQuant's advantage: **2-3x faster compression** with zero training. FAISS PQ requires k-means training per dataset; TurboQuant is data-oblivious.

---

## API Endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/demo-stats` | None | Pre-computed benchmark stats for all bit-widths |
| `POST` | `/demo-search` | API key | Search the pre-loaded demo corpus |
| `POST` | `/embed-and-compress` | API key | Embed custom texts + compress with TurboQuant |
| `POST` | `/search` | API key | Search a custom index with comparison |
| `POST` | `/recompress` | None | Re-compress at a different bit-width |
| `GET` | `/stats/{index_id}` | None | Compression statistics for an index |
| `GET` | `/health` | None | Health check |
| `GET` | `/docs` | None | Interactive Swagger API documentation |

---

## Dependencies

### Core Library (`turboquant/`)
- `numpy >= 1.24`
- `scipy >= 1.10`

### Web App (`app/` + `frontend/`)
- `fastapi >= 0.110`
- `uvicorn >= 0.27`
- `openai >= 1.0`
- `pydantic >= 2.0`
- `faiss-cpu` (optional, for FAISS PQ comparison)

---

## References

- **TurboQuant paper**: Zandieh, Daliri, Hadian, Mirrokni. *"TurboQuant: Online Vector Quantization"*. ICLR 2026. [arXiv:2504.19874](https://arxiv.org/abs/2504.19874)
- **Google Research blog post**: March 24, 2026
- **PolarQuant**: The first-stage algorithm that TurboQuant extends with QJL correction
- **QJL (Quantized Johnson-Lindenstrauss)**: The 1-bit sketch technique used for residual correction

---

## License

MIT
