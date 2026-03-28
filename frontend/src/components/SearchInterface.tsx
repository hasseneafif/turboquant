import { useState } from 'react';

interface Props {
  onSearch: (query: string, topK: number) => void;
  disabled: boolean;
  loading: boolean;
}

export default function SearchInterface({ onSearch, disabled, loading }: Props) {
  const [query, setQuery] = useState('');
  const [topK, setTopK] = useState(10);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (query.trim()) onSearch(query.trim(), topK);
  };

  return (
    <form onSubmit={handleSubmit} className="space-y-4">
      <div className="flex gap-3">
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Natural language query..."
          disabled={disabled}
          className="flex-1 rounded-md px-4 py-3 text-sm disabled:opacity-30"
        />
        <button
          type="submit"
          disabled={disabled || !query.trim() || loading}
          className="px-6 py-3 font-mono text-sm font-medium rounded-md transition-all
                     disabled:opacity-20 disabled:cursor-not-allowed flex items-center gap-2"
          style={{
            background: disabled || !query.trim() || loading ? 'var(--bg-elevated)' : 'var(--accent)',
            color: disabled || !query.trim() || loading ? 'var(--text-tertiary)' : 'var(--bg-base)',
          }}
        >
          {loading ? (
            <div
              className="w-3.5 h-3.5 rounded-full animate-spin"
              style={{ border: '2px solid var(--bg-base)', borderTopColor: 'transparent' }}
            />
          ) : (
            'Search'
          )}
        </button>
      </div>

      <div className="flex items-center gap-3">
        <label className="font-mono text-[10px] uppercase tracking-wider" style={{ color: 'var(--text-tertiary)' }}>
          Top-K
        </label>
        <input
          type="range"
          min={5} max={50} step={5}
          value={topK}
          onChange={(e) => setTopK(Number(e.target.value))}
          className="flex-1"
        />
        <span className="font-mono text-sm w-6 text-right" style={{ color: 'var(--accent)' }}>{topK}</span>
      </div>
    </form>
  );
}
