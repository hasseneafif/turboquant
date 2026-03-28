const BASE = '/api';

export interface CompressionStats {
  raw_bytes: number;
  compressed_bytes: number;
  ratio: number;
  savings_pct: number;
  time_ms: number;
  num_docs: number;
  dim: number;
  bits: number;
}

export interface EmbedAndCompressResponse {
  index_id: string;
  stats: CompressionStats;
  embed_time_ms: number;
}

export interface SearchResult {
  text: string;
  score: number;
  rank: number;
}

export interface MethodResult {
  method: string;
  results: SearchResult[];
  time_ms: number;
}

export interface SearchResponse {
  methods: MethodResult[];
  recall_at_k: number | null;
}

// ── Demo / Benchmark types ──────────────────────────────────────────

export interface BitWidthBenchmark {
  bits: number;
  tq_compressed_bytes: number;
  tq_ratio: number;
  tq_savings_pct: number;
  tq_compress_time_ms: number;
  faiss_compressed_bytes: number;
  faiss_ratio: number;
  faiss_compress_time_ms: number;
  tq_recall_at_10: number;
  tq_recall_at_50: number;
  faiss_recall_at_10: number;
  faiss_recall_at_50: number;
  tq_search_time_ms: number;
  faiss_search_time_ms: number;
  exact_search_time_ms: number;
}

export interface DemoStats {
  num_vectors: number;
  dim: number;
  raw_bytes: number;
  benchmarks: BitWidthBenchmark[];
  demo_index_id: string;
}

// ── API functions ───────────────────────────────────────────────────

export async function fetchDemoStats(): Promise<DemoStats | null> {
  try {
    const res = await fetch(`${BASE}/demo-stats`);
    if (!res.ok) return null;
    return res.json();
  } catch {
    return null;
  }
}

export async function demoSearch(
  query: string,
  topK: number,
  openaiApiKey: string,
  compare: boolean = true,
): Promise<SearchResponse> {
  const res = await fetch(`${BASE}/demo-search`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      query,
      top_k: topK,
      openai_api_key: openaiApiKey,
      compare,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Demo search failed');
  }
  return res.json();
}

export async function embedAndCompress(
  texts: string[],
  bits: number,
  openaiApiKey: string,
): Promise<EmbedAndCompressResponse> {
  const res = await fetch(`${BASE}/embed-and-compress`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ texts, bits, openai_api_key: openaiApiKey }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Embed & compress failed');
  }
  return res.json();
}

export async function searchIndex(
  query: string,
  indexId: string,
  topK: number,
  openaiApiKey: string,
  compare: boolean = true,
): Promise<SearchResponse> {
  const res = await fetch(`${BASE}/search`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      query,
      index_id: indexId,
      top_k: topK,
      openai_api_key: openaiApiKey,
      compare,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Search failed');
  }
  return res.json();
}

export async function recompress(
  indexId: string,
  bits: number,
): Promise<CompressionStats> {
  const res = await fetch(`${BASE}/recompress`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ index_id: indexId, bits }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Recompress failed');
  }
  return res.json();
}
