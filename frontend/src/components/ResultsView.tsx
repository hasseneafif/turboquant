import type { MethodResult } from '../api';

interface Props {
  methods: MethodResult[];
  recallAtK: number | null;
}

const METHOD_CONFIG: Record<string, { label: string; color: string; barClass: string }> = {
  turboquant: { label: 'TurboQuant', color: 'var(--accent)', barClass: 'bar-accent' },
  exact: { label: 'Exact', color: 'var(--text-secondary)', barClass: 'bar-muted' },
  faiss_pq: { label: 'FAISS PQ', color: 'var(--compare)', barClass: 'bar-compare' },
};

function getRankMap(method: MethodResult): Map<string, number> {
  const map = new Map<string, number>();
  for (const r of method.results) map.set(r.text, r.rank);
  return map;
}

function RankDelta({ current, exact }: { current: number; exact: number | undefined }) {
  if (exact === undefined) return null;
  const diff = exact - current;
  if (diff === 0) return null;
  return (
    <span
      className="font-mono text-[9px]"
      style={{ color: diff > 0 ? 'var(--accent)' : 'var(--danger)' }}
      title={`Exact rank: #${exact}`}
    >
      {diff > 0 ? `+${diff}` : diff}
    </span>
  );
}

export default function ResultsView({ methods, recallAtK }: Props) {
  if (methods.length === 0) return null;

  const exactMethod = methods.find((m) => m.method === 'exact');
  const exactRanks = exactMethod ? getRankMap(exactMethod) : null;

  return (
    <div className="space-y-5">
      {/* Metrics bar */}
      <div className="flex items-center gap-3 flex-wrap">
        {recallAtK !== null && (
          <div
            className="surface-elevated rounded-md px-4 py-2 flex items-center gap-2"
          >
            <span className="font-mono text-[10px] uppercase tracking-wider" style={{ color: 'var(--text-tertiary)' }}>
              Recall@K
            </span>
            <span
              className="font-display text-xl"
              style={{
                color: recallAtK >= 0.8 ? 'var(--accent)' : recallAtK >= 0.5 ? 'var(--compare)' : 'var(--danger)',
              }}
            >
              {(recallAtK * 100).toFixed(1)}%
            </span>
          </div>
        )}

        {methods.map((m) => {
          const cfg = METHOD_CONFIG[m.method] ?? { label: m.method, color: 'var(--text-secondary)' };
          return (
            <div key={m.method} className="surface-elevated rounded-md px-4 py-2 flex items-center gap-2">
              <div className="w-1.5 h-1.5 rounded-full" style={{ background: cfg.color }} />
              <span className="font-mono text-[10px]" style={{ color: cfg.color }}>{cfg.label}</span>
              <span className="font-mono text-xs" style={{ color: 'var(--text-primary)' }}>{m.time_ms.toFixed(1)}ms</span>
            </div>
          );
        })}
      </div>

      {/* Results grid */}
      <div className={`grid gap-5 ${
        methods.length >= 3 ? 'grid-cols-1 md:grid-cols-3' : methods.length === 2 ? 'grid-cols-1 md:grid-cols-2' : 'grid-cols-1'
      }`}>
        {methods.map((m, mi) => {
          const cfg = METHOD_CONFIG[m.method] ?? { label: m.method, color: 'var(--text-secondary)', barClass: 'bar-muted' };
          const maxScore = Math.max(...m.results.map((r) => Math.abs(r.score)), 0.001);
          const isApprox = m.method !== 'exact';

          return (
            <div key={m.method} className={`space-y-2 animate-reveal delay-${mi + 1}`}>
              {/* Method header */}
              <div className="flex items-center gap-2 pb-2" style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                <div className="w-2 h-2 rounded-full" style={{ background: cfg.color }} />
                <h3 className="font-mono text-xs font-medium" style={{ color: cfg.color }}>{cfg.label}</h3>
              </div>

              {/* Result items */}
              <div className="space-y-1.5">
                {m.results.map((r, ri) => {
                  const exactRank = isApprox && exactRanks ? exactRanks.get(r.text) : undefined;
                  return (
                    <div
                      key={r.rank}
                      className={`surface-elevated rounded-md px-3 py-2.5 animate-slide-left delay-${Math.min(ri + 1, 8)}`}
                    >
                      <div className="flex items-center gap-2 mb-1.5">
                        <span className="font-mono text-[10px] w-5 text-right" style={{ color: 'var(--text-tertiary)' }}>
                          {r.rank}
                        </span>
                        {isApprox && <RankDelta current={r.rank} exact={exactRank} />}
                        <div className="flex-1 h-1 rounded-sm overflow-hidden" style={{ background: 'var(--bg-base)' }}>
                          <div
                            className="h-full rounded-sm transition-all duration-500"
                            style={{
                              width: `${(Math.abs(r.score) / maxScore) * 100}%`,
                              background: `linear-gradient(90deg, ${cfg.color}, ${cfg.color}80)`,
                            }}
                          />
                        </div>
                        <span className="font-mono text-[10px] shrink-0" style={{ color: 'var(--text-tertiary)' }}>
                          {r.score.toFixed(3)}
                        </span>
                      </div>
                      <p className="text-xs leading-relaxed line-clamp-2" style={{ color: 'var(--text-secondary)' }}>
                        {r.text}
                      </p>
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
