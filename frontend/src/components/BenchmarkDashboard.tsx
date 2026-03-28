import type { DemoStats, BitWidthBenchmark } from '../api';

interface Props {
  stats: DemoStats;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatMs(ms: number): string {
  if (ms < 1) return `<1ms`;
  if (ms < 1000) return `${ms.toFixed(0)}ms`;
  return `${(ms / 1000).toFixed(1)}s`;
}

/* ── Recall Curve (SVG) ──────────────────────────────────────────── */

function RecallCurve({ benchmarks }: { benchmarks: BitWidthBenchmark[] }) {
  const sorted = [...benchmarks].sort((a, b) => a.bits - b.bits);
  const W = 300, H = 180, PL = 44, PR = 16, PT = 24, PB = 32;
  const pW = W - PL - PR;
  const pH = H - PT - PB;

  const xVals = sorted.map((b) => b.bits);
  const xMin = Math.min(...xVals), xMax = Math.max(...xVals);
  const x = (v: number) => PL + ((v - xMin) / (xMax - xMin || 1)) * pW;

  // Y scale: adaptive based on data
  const allRecall = sorted.flatMap((b) => [b.tq_recall_at_10, b.faiss_recall_at_10].filter(v => v > 0));
  const yMin = Math.max(0, Math.floor((Math.min(...allRecall) - 0.05) * 10) / 10);
  const yMax = Math.min(1, Math.ceil((Math.max(...allRecall) + 0.02) * 10) / 10);
  const y = (v: number) => PT + ((yMax - v) / (yMax - yMin || 1)) * pH;

  const tqPts = sorted.map((b) => `${x(b.bits)},${y(b.tq_recall_at_10)}`).join(' ');
  const hasFaiss = sorted.some((b) => b.faiss_recall_at_10 > 0);
  const faissPts = hasFaiss
    ? sorted.map((b) => `${x(b.bits)},${y(b.faiss_recall_at_10)}`).join(' ')
    : '';

  const gridLines = [];
  for (let v = yMin; v <= yMax + 0.001; v += 0.05) {
    gridLines.push(Math.round(v * 100) / 100);
  }

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ maxWidth: '320px' }}>
      {/* Grid */}
      {gridLines.map((v) => (
        <g key={v}>
          <line x1={PL} x2={W - PR} y1={y(v)} y2={y(v)} stroke="var(--border-subtle)" strokeWidth="0.5" />
          <text x={PL - 6} y={y(v) + 3} textAnchor="end" fill="var(--text-tertiary)" fontSize="8" fontFamily="var(--font-mono)">
            {(v * 100).toFixed(0)}
          </text>
        </g>
      ))}

      {/* X labels */}
      {sorted.map((b) => (
        <text key={b.bits} x={x(b.bits)} y={H - 8} textAnchor="middle" fill="var(--text-tertiary)" fontSize="9" fontFamily="var(--font-mono)">
          {b.bits}-bit
        </text>
      ))}

      {/* Y axis label */}
      <text x={4} y={PT + pH / 2} textAnchor="middle" fill="var(--text-tertiary)" fontSize="7" fontFamily="var(--font-mono)"
        transform={`rotate(-90 4 ${PT + pH / 2})`}>
        Recall@10 (%)
      </text>

      {/* FAISS line */}
      {hasFaiss && (
        <>
          <polyline points={faissPts} fill="none" stroke="var(--compare)" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" opacity="0.8" />
          {sorted.filter(b => b.faiss_recall_at_10 > 0).map((b) => (
            <circle key={b.bits} cx={x(b.bits)} cy={y(b.faiss_recall_at_10)} r="3" fill="var(--compare)" />
          ))}
        </>
      )}

      {/* TurboQuant line */}
      <polyline points={tqPts} fill="none" stroke="var(--accent)" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      {sorted.map((b) => (
        <circle key={b.bits} cx={x(b.bits)} cy={y(b.tq_recall_at_10)} r="3.5" fill="var(--accent)" />
      ))}

      {/* Legend */}
      <line x1={PL + 2} x2={PL + 14} y1={10} y2={10} stroke="var(--accent)" strokeWidth="2" />
      <text x={PL + 18} y={13} fill="var(--text-secondary)" fontSize="8" fontFamily="var(--font-mono)">TurboQuant</text>
      {hasFaiss && (
        <>
          <line x1={PL + 95} x2={PL + 107} y1={10} y2={10} stroke="var(--compare)" strokeWidth="1.5" />
          <text x={PL + 111} y={13} fill="var(--text-secondary)" fontSize="8" fontFamily="var(--font-mono)">FAISS PQ</text>
        </>
      )}
    </svg>
  );
}

/* ── Memory Bar ──────────────────────────────────────────────────── */

function MemoryBar({
  label, bytes, fraction, variant, delay,
}: {
  label: string; bytes: number; fraction: number;
  variant: 'accent' | 'compare' | 'muted';
  delay: number;
}) {
  return (
    <div className={`animate-slide-left delay-${delay}`}>
      <div className="flex justify-between items-baseline mb-1">
        <span className="font-mono text-xs" style={{ color: 'var(--text-secondary)' }}>{label}</span>
        <span className="font-mono text-xs" style={{ color: 'var(--text-tertiary)' }}>{formatBytes(bytes)}</span>
      </div>
      <div className="h-3 rounded-sm overflow-hidden" style={{ background: 'var(--bg-elevated)' }}>
        <div
          className={`h-full rounded-sm animate-bar delay-${delay + 1}`}
          style={{
            width: `${Math.max(fraction * 100, 0.8)}%`,
            background: variant === 'accent'
              ? 'linear-gradient(90deg, var(--accent), rgba(0,220,130,0.5))'
              : variant === 'compare'
              ? 'linear-gradient(90deg, var(--compare), rgba(255,184,0,0.5))'
              : 'linear-gradient(90deg, var(--text-tertiary), rgba(72,79,88,0.3))',
          }}
        />
      </div>
    </div>
  );
}

/* ── Stat Pill ───────────────────────────────────────────────────── */

function Stat({ label, value, sub, variant = 'default' }: {
  label: string; value: string; sub?: string;
  variant?: 'default' | 'accent' | 'compare';
}) {
  const valueColor = variant === 'accent' ? 'var(--accent)' : variant === 'compare' ? 'var(--compare)' : 'var(--text-primary)';
  return (
    <div className="surface-elevated rounded-md px-4 py-3">
      <div className="font-display text-2xl tracking-tight" style={{ color: valueColor }}>{value}</div>
      <div className="font-mono text-[10px] uppercase tracking-wider mt-1" style={{ color: 'var(--text-tertiary)' }}>{label}</div>
      {sub && <div className="font-mono text-[10px] mt-0.5" style={{ color: 'var(--text-tertiary)', opacity: 0.7 }}>{sub}</div>}
    </div>
  );
}

/* ── Main Component ──────────────────────────────────────────────── */

export default function BenchmarkDashboard({ stats }: Props) {
  const bm4 = stats.benchmarks.find((b) => b.bits === 4);
  const bm3 = stats.benchmarks.find((b) => b.bits === 3);
  const bm2 = stats.benchmarks.find((b) => b.bits === 2);

  if (!bm4) return null;

  const rawMB = stats.raw_bytes / (1024 * 1024);

  return (
    <div className="space-y-8">
      {/* ── Hero number ──────────────────────────────────────── */}
      <div className="surface rounded-lg p-8 animate-reveal">
        <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-6">
          <div>
            <div className="font-display text-7xl tracking-tight leading-none" style={{ color: 'var(--accent)' }}>
              {bm4.tq_ratio}x
            </div>
            <p className="font-mono text-sm mt-3" style={{ color: 'var(--text-secondary)' }}>
              <span style={{ color: 'var(--text-primary)' }}>{stats.num_vectors.toLocaleString()}</span> embeddings
              &middot; {stats.dim}d &middot; compressed in{' '}
              <span style={{ color: 'var(--accent)' }}>{formatMs(bm4.tq_compress_time_ms)}</span>
            </p>
            <p className="font-mono text-xs mt-1" style={{ color: 'var(--text-tertiary)' }}>
              zero training &middot; zero dataset tuning &middot; data-oblivious
            </p>
          </div>

          {/* Quick stat pills */}
          <div className="flex gap-3">
            <div className="text-right">
              <div className="font-display text-3xl" style={{ color: 'var(--text-primary)' }}>{rawMB.toFixed(1)}</div>
              <div className="font-mono text-[10px] uppercase" style={{ color: 'var(--text-tertiary)' }}>MB original</div>
            </div>
            <div className="font-display text-3xl" style={{ color: 'var(--text-tertiary)' }}>&rarr;</div>
            <div className="text-left">
              <div className="font-display text-3xl" style={{ color: 'var(--accent)' }}>
                {(bm4.tq_compressed_bytes / (1024 * 1024)).toFixed(1)}
              </div>
              <div className="font-mono text-[10px] uppercase" style={{ color: 'var(--text-tertiary)' }}>MB compressed</div>
            </div>
          </div>
        </div>
      </div>

      {/* ── Two-column: Memory + Recall ──────────────────────── */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Memory footprint */}
        <div className="surface rounded-lg p-6 animate-reveal delay-1">
          <h3 className="font-mono text-[10px] uppercase tracking-widest mb-4" style={{ color: 'var(--text-tertiary)' }}>
            Memory Footprint
          </h3>
          <div className="space-y-3">
            <MemoryBar label="Original (float32)" bytes={stats.raw_bytes} fraction={1} variant="muted" delay={2} />
            <MemoryBar label="TurboQuant 4-bit" bytes={bm4.tq_compressed_bytes} fraction={bm4.tq_compressed_bytes / stats.raw_bytes} variant="accent" delay={3} />
            {bm3 && <MemoryBar label="TurboQuant 3-bit" bytes={bm3.tq_compressed_bytes} fraction={bm3.tq_compressed_bytes / stats.raw_bytes} variant="accent" delay={4} />}
            {bm2 && <MemoryBar label="TurboQuant 2-bit" bytes={bm2.tq_compressed_bytes} fraction={bm2.tq_compressed_bytes / stats.raw_bytes} variant="accent" delay={5} />}
            {bm4.faiss_compressed_bytes > 0 && (
              <MemoryBar label="FAISS PQ (4-bit)" bytes={bm4.faiss_compressed_bytes} fraction={bm4.faiss_compressed_bytes / stats.raw_bytes} variant="compare" delay={6} />
            )}
          </div>
        </div>

        {/* Recall curve */}
        <div className="surface rounded-lg p-6 animate-reveal delay-2">
          <h3 className="font-mono text-[10px] uppercase tracking-widest mb-4" style={{ color: 'var(--text-tertiary)' }}>
            Recall@10 vs Bit-width
          </h3>
          <div className="flex items-center justify-center" style={{ background: 'var(--bg-elevated)', borderRadius: '6px', padding: '12px' }}>
            <RecallCurve benchmarks={stats.benchmarks} />
          </div>
        </div>
      </div>

      {/* ── Performance stats ────────────────────────────────── */}
      <div className="animate-reveal delay-3">
        <h3 className="font-mono text-[10px] uppercase tracking-widest mb-3" style={{ color: 'var(--text-tertiary)' }}>
          Performance at 4-bit
        </h3>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          <Stat label="TQ Compress" value={formatMs(bm4.tq_compress_time_ms)} sub="zero training" variant="accent" />
          <Stat
            label="FAISS Compress"
            value={bm4.faiss_compress_time_ms > 0 ? formatMs(bm4.faiss_compress_time_ms) : 'N/A'}
            sub={bm4.faiss_compress_time_ms > 0 ? `${(bm4.faiss_compress_time_ms / bm4.tq_compress_time_ms).toFixed(1)}x slower` : 'not installed'}
            variant="compare"
          />
          <Stat label="TQ Recall@10" value={`${(bm4.tq_recall_at_10 * 100).toFixed(1)}%`} variant="accent" />
          <Stat
            label="FAISS Recall@10"
            value={bm4.faiss_recall_at_10 > 0 ? `${(bm4.faiss_recall_at_10 * 100).toFixed(1)}%` : 'N/A'}
            variant="compare"
          />
        </div>
      </div>

      {/* ── Tags ─────────────────────────────────────────────── */}
      <div className="flex flex-wrap gap-2 animate-reveal delay-4">
        {['No k-means training', 'Data-oblivious', 'Near-optimal compression', `${stats.dim}-dim`].map((tag) => (
          <span
            key={tag}
            className="font-mono text-[10px] uppercase tracking-wider px-3 py-1 rounded-sm"
            style={{ background: 'var(--accent-dim)', color: 'var(--accent)', border: '1px solid var(--accent-muted)' }}
          >
            {tag}
          </span>
        ))}
      </div>
    </div>
  );
}
