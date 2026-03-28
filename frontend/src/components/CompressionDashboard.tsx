import { useEffect, useState } from 'react';
import type { CompressionStats } from '../api';

interface Props {
  stats: CompressionStats | null;
  onBitsChange: (bits: number) => void;
  loading: boolean;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function AnimatedNumber({ value, decimals = 1 }: { value: number; decimals?: number }) {
  const [display, setDisplay] = useState(0);

  useEffect(() => {
    const duration = 600;
    const start = display;
    const diff = value - start;
    const startTime = performance.now();

    const tick = (now: number) => {
      const elapsed = now - startTime;
      const progress = Math.min(elapsed / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      setDisplay(start + diff * eased);
      if (progress < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }, [value]);

  return <span>{display.toFixed(decimals)}</span>;
}

export default function CompressionDashboard({ stats, onBitsChange, loading }: Props) {
  const bits = stats?.bits ?? 4;

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between">
        <h3 className="font-mono text-[10px] uppercase tracking-widest" style={{ color: 'var(--text-tertiary)' }}>
          Compression
        </h3>
        <div className="flex items-center gap-1.5">
          {[2, 3, 4].map((b) => (
            <button
              key={b}
              onClick={() => onBitsChange(b)}
              disabled={loading || !stats}
              className="px-3 py-1 font-mono text-xs rounded-sm transition-all disabled:opacity-30"
              style={{
                background: bits === b ? 'var(--accent)' : 'var(--bg-elevated)',
                color: bits === b ? 'var(--bg-base)' : 'var(--text-tertiary)',
                border: `1px solid ${bits === b ? 'var(--accent)' : 'var(--border-default)'}`,
              }}
            >
              {b}-bit
            </button>
          ))}
        </div>
      </div>

      {!stats ? (
        <div className="py-12 text-center">
          <p className="font-mono text-xs" style={{ color: 'var(--text-tertiary)' }}>
            Embed documents to see stats
          </p>
        </div>
      ) : (
        <>
          {/* Ratio */}
          <div className="text-center py-4">
            <div className="font-display text-6xl tracking-tight" style={{ color: 'var(--accent)' }}>
              <AnimatedNumber value={stats.ratio} />x
            </div>
            <div className="font-mono text-[10px] uppercase tracking-wider mt-1" style={{ color: 'var(--text-tertiary)' }}>
              compression ratio
            </div>
          </div>

          {/* Bars */}
          <div className="space-y-3">
            <div>
              <div className="flex justify-between font-mono text-xs mb-1">
                <span style={{ color: 'var(--text-secondary)' }}>Original</span>
                <span style={{ color: 'var(--text-tertiary)' }}>{formatBytes(stats.raw_bytes)}</span>
              </div>
              <div className="h-3 rounded-sm overflow-hidden" style={{ background: 'var(--bg-elevated)' }}>
                <div className="h-full rounded-sm" style={{ width: '100%', background: 'var(--text-tertiary)' }} />
              </div>
            </div>
            <div>
              <div className="flex justify-between font-mono text-xs mb-1">
                <span style={{ color: 'var(--text-secondary)' }}>TurboQuant ({stats.bits}-bit)</span>
                <span style={{ color: 'var(--text-tertiary)' }}>{formatBytes(stats.compressed_bytes)}</span>
              </div>
              <div className="h-3 rounded-sm overflow-hidden" style={{ background: 'var(--bg-elevated)' }}>
                <div
                  className="h-full rounded-sm transition-all duration-700 ease-out"
                  style={{
                    width: `${Math.max((stats.compressed_bytes / stats.raw_bytes) * 100, 1)}%`,
                    background: 'linear-gradient(90deg, var(--accent), rgba(0,220,130,0.5))',
                  }}
                />
              </div>
            </div>
          </div>

          {/* Stats */}
          <div className="grid grid-cols-3 gap-2">
            {[
              { label: 'Savings', value: `${stats.savings_pct.toFixed(1)}%` },
              { label: 'Time', value: `${stats.time_ms.toFixed(0)}ms` },
              { label: 'Dim', value: `${stats.dim}` },
            ].map((s) => (
              <div key={s.label} className="surface-elevated rounded-md p-2.5 text-center">
                <div className="font-mono text-sm" style={{ color: 'var(--text-primary)' }}>{s.value}</div>
                <div className="font-mono text-[9px] uppercase" style={{ color: 'var(--text-tertiary)' }}>{s.label}</div>
              </div>
            ))}
          </div>
        </>
      )}

      {loading && (
        <div className="flex items-center justify-center gap-2">
          <div
            className="w-3.5 h-3.5 rounded-full animate-spin"
            style={{ border: '2px solid var(--accent)', borderTopColor: 'transparent' }}
          />
          <span className="font-mono text-xs" style={{ color: 'var(--accent)' }}>Compressing...</span>
        </div>
      )}
    </div>
  );
}
