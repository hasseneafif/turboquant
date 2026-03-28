import { useState } from 'react';

interface Props {
  apiKey: string;
  onChange: (key: string) => void;
  hasDemoData?: boolean;
}

export default function ApiKeyInput({ apiKey, onChange, hasDemoData }: Props) {
  const [visible, setVisible] = useState(false);

  return (
    <div className="space-y-1">
      <div className="flex items-center gap-3">
        <label className="font-mono text-[10px] uppercase tracking-wider whitespace-nowrap" style={{ color: 'var(--text-tertiary)' }}>
          Key
        </label>
        <div className="relative flex-1">
          <input
            type={visible ? 'text' : 'password'}
            value={apiKey}
            onChange={(e) => onChange(e.target.value)}
            placeholder="sk-..."
            className="w-full rounded-md px-3 py-2 text-xs"
          />
          <button
            type="button"
            onClick={() => setVisible(!visible)}
            className="absolute right-2 top-1/2 -translate-y-1/2 font-mono text-[10px] transition-colors"
            style={{ color: 'var(--text-tertiary)' }}
          >
            {visible ? 'hide' : 'show'}
          </button>
        </div>
        {apiKey && (
          <div className="w-2 h-2 rounded-full" style={{ background: 'var(--accent)', boxShadow: '0 0 6px var(--accent-muted)' }} />
        )}
      </div>
      {hasDemoData && !apiKey && (
        <p className="font-mono text-[10px] pl-8" style={{ color: 'var(--text-tertiary)' }}>
          Only needed for search queries
        </p>
      )}
    </div>
  );
}
