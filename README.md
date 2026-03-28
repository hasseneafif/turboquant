# TurboQuant Semantic Search

A full-stack demo of **TurboQuant** (Google's ICLR 2026 data-oblivious vector quantization) with side-by-side comparison against FAISS Product Quantization and exact brute-force search.

![TurboQuant](https://i.imgur.com/N5KtB4S.png)

The core `turboquant/` library is a **faithful, from-scratch implementation** of the [paper](https://arxiv.org/abs/2504.19874) — including the QJL residual correction stage that existing community packages omit entirely.

---

## What It Does

- **Pre-loads 5,000 embeddings** with pre-computed benchmarks across 2/3/4-bit compression
- **Hero dashboard** with compression ratios, recall curves, and speed comparisons — no API key needed
- **Interactive search** against the demo corpus (API key only needed to embed your query)
- **Custom documents** — embed and compress your own texts on top
- **Three-way comparison**: TurboQuant vs FAISS PQ vs exact brute-force with recall metrics

---

## Why From Scratch?

We audited `turboquant-vectors` (v0.3.0) and found significant deviations from the paper:

| Component | Community Package | This Implementation |
|---|---|---|
| Lloyd-Max codebook | Gaussian approximation | **Exact Beta distribution via scipy** |
| QJL 1-bit residual correction | **Missing entirely** | **Full implementation** with unbiased estimator |
| Asymmetric search | Decompress + brute-force cosine | **Asymmetric with QJL correction** |
| Bit-packing | Stored as uint8 | **Actually packed in memory** |

The QJL correction is the main theoretical contribution — it eliminates systematic bias in inner product estimation. Without it, you're just running PolarQuant under a different name.

---

## Quick Start

### Prerequisites

- Python 3.10+, Node.js 18+, OpenAI API key

### Install & Run

```bash
pip install -r requirements.txt
pip install faiss-cpu  # optional, for FAISS PQ comparison

cd frontend && npm install && npm run build && cd ..

# Generate seed embeddings (one-time, ~$0.10)
python scripts/generate_seed_data.py --api-key sk-your-key-here

python run.py  # http://localhost:8000
```

Benchmark dashboard loads immediately — no API key needed to browse. Enter your key to search.

### Development Mode

```bash
# Terminal 1: Backend
python -m uvicorn app.main:app --reload --port 8000

# Terminal 2: Frontend (proxies /api to backend)
cd frontend && npm run dev
```

---

## Standalone Library

The `turboquant/` package works independently (numpy + scipy only):

```python
import numpy as np
from turboquant import compress, search, brute_force_search

embeddings = np.random.randn(1000, 1536).astype(np.float32)
compressed = compress(embeddings, bits=4, seed=42)

print(f"Compression: {compressed.compression_ratio:.1f}x")

query = np.random.randn(1536).astype(np.float32)
indices, scores = search(compressed, query, top_k=10)

# Save and load
compressed.save("my_index.npz")
```

| Parameter | Default | Description |
|---|---|---|
| `bits` | `4` | Total bits per coordinate (2-4). PolarQuant uses `bits-1`, QJL uses 1. |
| `seed` | `42` | Random seed for rotation matrix and QJL projection. |
| `qjl_dim` | `dim` | QJL projection dimension. Reduce for speed/memory tradeoff. |

---

## How It Works

**Stage 1 — PolarQuant (b-1 bits):** Extract norm, normalize, apply random orthogonal rotation (makes coordinates follow a predictable Beta distribution), then scalar-quantize each coordinate with precomputed Lloyd-Max centroids.

**Stage 2 — QJL (1 bit):** Compute quantization residual, project through a random Gaussian matrix, store only the sign bits. At search time these provide an additive correction creating an **unbiased inner product estimator**.

---

## Benchmarks (5,000 OpenAI embeddings, dim=1536)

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
| `GET` | `/demo-stats` | None | Pre-computed benchmark stats |
| `POST` | `/demo-search` | API key | Search the demo corpus |
| `POST` | `/embed-and-compress` | API key | Embed custom texts + compress |
| `POST` | `/search` | API key | Search custom index with comparison |
| `POST` | `/recompress` | None | Re-compress at different bit-width |
| `GET` | `/docs` | None | Swagger API documentation |

---

## References

- **Paper**: Zandieh, Daliri, Hadian, Mirrokni. *"TurboQuant: Online Vector Quantization"*. ICLR 2026. [arXiv:2504.19874](https://arxiv.org/abs/2504.19874)
- **Google Research blog**: March 24, 2026

MIT License
