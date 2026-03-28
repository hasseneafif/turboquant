import { useEffect, useState } from 'react';
import ApiKeyInput from './components/ApiKeyInput';
import BenchmarkDashboard from './components/BenchmarkDashboard';
import DocumentInput from './components/DocumentInput';
import CompressionDashboard from './components/CompressionDashboard';
import SearchInterface from './components/SearchInterface';
import ResultsView from './components/ResultsView';
import {
  fetchDemoStats,
  demoSearch,
  embedAndCompress,
  searchIndex,
  recompress,
  type CompressionStats,
  type DemoStats,
  type MethodResult,
} from './api';

function App() {
  const [apiKey, setApiKey] = useState('');

  const [demoStats, setDemoStats] = useState<DemoStats | null>(null);
  const [demoLoading, setDemoLoading] = useState(true);

  const [methods, setMethods] = useState<MethodResult[]>([]);
  const [recallAtK, setRecallAtK] = useState<number | null>(null);
  const [searching, setSearching] = useState(false);

  const [customOpen, setCustomOpen] = useState(false);
  const [documents, setDocuments] = useState<string[]>([]);
  const [customIndexId, setCustomIndexId] = useState<string | null>(null);
  const [customStats, setCustomStats] = useState<CompressionStats | null>(null);
  const [embedTime, setEmbedTime] = useState<number | null>(null);
  const [compressing, setCompressing] = useState(false);

  const [error, setError] = useState<string | null>(null);

  const activeMode = customIndexId ? 'custom' : 'demo';
  const hasDemoData = demoStats !== null;

  useEffect(() => {
    fetchDemoStats()
      .then((s) => setDemoStats(s))
      .finally(() => setDemoLoading(false));
  }, []);

  const handleSearch = async (query: string, topK: number) => {
    if (!apiKey) return;
    setSearching(true);
    setError(null);
    try {
      const res = activeMode === 'custom' && customIndexId
        ? await searchIndex(query, customIndexId, topK, apiKey, true)
        : await demoSearch(query, topK, apiKey, true);
      setMethods(res.methods);
      setRecallAtK(res.recall_at_k);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setSearching(false);
    }
  };

  const handleEmbedAndCompress = async () => {
    if (!apiKey || documents.length === 0) return;
    setError(null);
    setCompressing(true);
    setMethods([]);
    setRecallAtK(null);
    try {
      const res = await embedAndCompress(documents, customStats?.bits ?? 4, apiKey);
      setCustomIndexId(res.index_id);
      setCustomStats(res.stats);
      setEmbedTime(res.embed_time_ms);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setCompressing(false);
    }
  };

  const handleBitsChange = async (bits: number) => {
    if (!customIndexId) return;
    setCompressing(true);
    setError(null);
    try {
      setCustomStats(await recompress(customIndexId, bits));
    } catch (e: any) {
      setError(e.message);
    } finally {
      setCompressing(false);
    }
  };

  const switchToDemo = () => {
    setCustomIndexId(null);
    setCustomStats(null);
    setMethods([]);
    setRecallAtK(null);
  };

  return (
    <div className="min-h-screen">
      {/* ── Header ──────────────────────────────────────────────── */}
      <header className="sticky top-0 z-20" style={{ background: 'var(--bg-base)', borderBottom: '1px solid var(--border-subtle)' }}>
        <div className="max-w-7xl mx-auto px-8 py-4 flex items-center justify-between">
          <div className="flex items-center gap-4">
            <h1 className="font-display text-2xl tracking-tight" style={{ color: 'var(--text-primary)' }}>
              <span style={{ color: 'var(--accent)' }}>Turbo</span>Quant
            </h1>
            <div className="h-4 w-px" style={{ background: 'var(--border-default)' }} />
            <span className="text-xs font-mono tracking-wider uppercase" style={{ color: 'var(--text-tertiary)' }}>
              {activeMode === 'demo' && hasDemoData
                ? `${demoStats.num_vectors.toLocaleString()} vectors loaded`
                : activeMode === 'custom'
                ? 'Custom index'
                : 'ICLR 2026'}
            </span>
          </div>
          <div className="w-80">
            <ApiKeyInput apiKey={apiKey} onChange={setApiKey} hasDemoData={hasDemoData} />
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-8 py-10 space-y-10">
        {/* Error */}
        {error && (
          <div
            className="rounded-md px-4 py-3 text-sm font-mono animate-reveal"
            style={{ background: 'rgba(255, 107, 107, 0.08)', border: '1px solid rgba(255, 107, 107, 0.2)', color: 'var(--danger)' }}
          >
            {error}
          </div>
        )}

        {/* ── Section 1: Benchmark Hero ─────────────────────────── */}
        {demoLoading ? (
          <div className="surface rounded-lg p-16 text-center animate-fade">
            <div
              className="w-8 h-8 rounded-full mx-auto mb-4 animate-spin"
              style={{ border: '2px solid var(--border-default)', borderTopColor: 'var(--accent)' }}
            />
            <p className="font-mono text-sm" style={{ color: 'var(--text-tertiary)' }}>
              Loading benchmark data...
            </p>
          </div>
        ) : hasDemoData ? (
          <section className="animate-reveal">
            <BenchmarkDashboard stats={demoStats} />
          </section>
        ) : (
          <div className="surface rounded-lg p-16 text-center">
            <p className="font-mono text-sm" style={{ color: 'var(--text-secondary)' }}>
              No demo data.{' '}
              <code style={{ color: 'var(--accent)', fontSize: '0.8em' }}>python scripts/generate_seed_data.py</code>
            </p>
          </div>
        )}

        {/* ── Section 2: Search ────────────────────────────────── */}
        <section className="animate-reveal delay-2">
          <div className="flex items-baseline justify-between mb-4">
            <div className="flex items-center gap-3">
              <div className="w-1.5 h-1.5 rounded-full" style={{ background: 'var(--accent)' }} />
              <h2 className="font-display text-xl" style={{ color: 'var(--text-primary)' }}>
                {activeMode === 'demo' ? 'Search' : 'Search Custom Index'}
              </h2>
            </div>
            {customIndexId && (
              <button
                onClick={switchToDemo}
                className="font-mono text-xs transition-colors hover:underline"
                style={{ color: 'var(--accent)' }}
              >
                back to demo
              </button>
            )}
          </div>

          <div className="surface rounded-lg p-6">
            {!apiKey && (
              <p className="font-mono text-xs mb-4" style={{ color: 'var(--text-tertiary)' }}>
                API key required to embed queries.{hasDemoData && ' Benchmarks above are pre-computed.'}
              </p>
            )}
            <SearchInterface
              onSearch={handleSearch}
              disabled={!apiKey || (!hasDemoData && !customIndexId)}
              loading={searching}
            />
          </div>
        </section>

        {/* ── Results ──────────────────────────────────────────── */}
        {methods.length > 0 && (
          <section className="animate-reveal">
            <ResultsView methods={methods} recallAtK={recallAtK} />
          </section>
        )}

        {/* ── Section 3: Custom Documents ──────────────────────── */}
        <section className="animate-reveal delay-4">
          <button
            onClick={() => setCustomOpen(!customOpen)}
            className="w-full surface rounded-lg px-6 py-5 flex items-center justify-between text-left transition-colors group"
            style={{ cursor: 'pointer' }}
          >
            <div className="flex items-center gap-3">
              <div className="w-1.5 h-1.5 rounded-full" style={{ background: 'var(--text-tertiary)' }} />
              <div>
                <h2 className="font-display text-xl" style={{ color: 'var(--text-primary)' }}>
                  Custom Documents
                </h2>
                <p className="font-mono text-xs mt-0.5" style={{ color: 'var(--text-tertiary)' }}>
                  Embed and compress your own texts
                </p>
              </div>
            </div>
            <svg
              className={`w-4 h-4 transition-transform duration-300 ${customOpen ? 'rotate-180' : ''}`}
              style={{ color: 'var(--text-tertiary)' }}
              fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}
            >
              <path strokeLinecap="round" strokeLinejoin="round" d="M19 9l-7 7-7-7" />
            </svg>
          </button>

          {customOpen && (
            <div className="surface rounded-b-lg border-t-0 -mt-px px-6 pb-6 pt-5 animate-fade">
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
                <div>
                  <DocumentInput documents={documents} onDocumentsChange={setDocuments} />
                  <div className="mt-5">
                    <button
                      onClick={handleEmbedAndCompress}
                      disabled={!apiKey || documents.length === 0 || compressing}
                      className="w-full py-3 font-mono text-sm font-medium rounded-md transition-all
                                 disabled:opacity-30 disabled:cursor-not-allowed
                                 flex items-center justify-center gap-2"
                      style={{
                        background: !apiKey || documents.length === 0 || compressing
                          ? 'var(--bg-elevated)'
                          : 'var(--accent)',
                        color: !apiKey || documents.length === 0 || compressing
                          ? 'var(--text-tertiary)'
                          : 'var(--bg-base)',
                      }}
                    >
                      {compressing ? (
                        <>
                          <div
                            className="w-3.5 h-3.5 rounded-full animate-spin"
                            style={{ border: '2px solid var(--bg-base)', borderTopColor: 'transparent' }}
                          />
                          Processing...
                        </>
                      ) : (
                        `Embed & Compress (${documents.length})`
                      )}
                    </button>
                    {embedTime && (
                      <p className="font-mono text-xs text-center mt-2" style={{ color: 'var(--text-tertiary)' }}>
                        Embedded in {(embedTime / 1000).toFixed(1)}s
                      </p>
                    )}
                  </div>
                </div>
                <CompressionDashboard stats={customStats} onBitsChange={handleBitsChange} loading={compressing} />
              </div>
            </div>
          )}
        </section>
      </main>

      {/* Footer */}
      <footer className="max-w-7xl mx-auto px-8 pb-10 pt-4">
        <div className="flex items-center gap-2 font-mono text-xs" style={{ color: 'var(--text-tertiary)' }}>
          <span>Google Research ICLR 2026</span>
          <span style={{ color: 'var(--border-default)' }}>/</span>
          <span>Data-oblivious vector quantization</span>
        </div>
      </footer>
    </div>
  );
}

export default App;
