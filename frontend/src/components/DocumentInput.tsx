import { useState } from 'react';

interface Props {
  documents: string[];
  onDocumentsChange: (docs: string[]) => void;
}

const SAMPLE_DOCS = [
  "The transformer architecture revolutionized natural language processing by introducing self-attention mechanisms.",
  "Quantum computing leverages quantum mechanical phenomena like superposition and entanglement to process information.",
  "CRISPR-Cas9 gene editing technology allows precise modifications to DNA sequences in living organisms.",
  "The James Webb Space Telescope captures infrared light from the earliest galaxies formed after the Big Bang.",
  "Retrieval-augmented generation combines large language models with external knowledge bases for more accurate responses.",
  "Neural radiance fields (NeRF) create photorealistic 3D scenes from a sparse set of 2D photographs.",
  "Solid-state batteries replace liquid electrolytes with solid materials, potentially doubling energy density.",
  "Federated learning trains machine learning models across decentralized devices without sharing raw data.",
  "mRNA vaccine technology programs cells to produce proteins that trigger immune responses against specific pathogens.",
  "Graph neural networks process data structured as graphs, enabling applications in molecular discovery and social networks.",
  "Autonomous vehicles use sensor fusion combining LiDAR, cameras, and radar for real-time environmental perception.",
  "Protein structure prediction with AlphaFold solved a 50-year grand challenge in computational biology.",
  "Differential privacy adds calibrated noise to data queries, providing mathematical guarantees of individual privacy.",
  "Neuromorphic chips mimic biological neural networks, enabling extremely energy-efficient AI inference at the edge.",
  "Carbon capture and storage technologies extract CO2 from industrial emissions and sequester it underground.",
  "Reinforcement learning from human feedback (RLHF) aligns language model outputs with human preferences and values.",
  "Photonic computing uses light instead of electricity for matrix operations, achieving orders-of-magnitude speedups.",
  "Digital twins create virtual replicas of physical systems, enabling simulation and predictive maintenance.",
  "Sparse mixture-of-experts models activate only a subset of parameters per input, scaling to trillions of parameters efficiently.",
  "Room-temperature superconductors would revolutionize power transmission, magnetic levitation, and quantum computing.",
];

export default function DocumentInput({ documents, onDocumentsChange }: Props) {
  const [text, setText] = useState('');

  const addDocuments = () => {
    const newDocs = text.split('\n').map((l) => l.trim()).filter((l) => l.length > 0);
    if (newDocs.length > 0) {
      onDocumentsChange([...documents, ...newDocs]);
      setText('');
    }
  };

  const removeDoc = (idx: number) => {
    onDocumentsChange(documents.filter((_, i) => i !== idx));
  };

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <h3 className="font-mono text-[10px] uppercase tracking-widest" style={{ color: 'var(--text-tertiary)' }}>
          Documents
        </h3>
        <span className="font-mono text-xs" style={{ color: 'var(--text-tertiary)' }}>{documents.length} loaded</span>
      </div>

      <textarea
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="Paste documents (one per line)..."
        rows={4}
        className="w-full rounded-md px-3 py-2 text-xs resize-y"
      />

      <div className="flex gap-2">
        <button
          onClick={addDocuments}
          disabled={!text.trim()}
          className="px-4 py-2 font-mono text-xs rounded-md transition-all disabled:opacity-30"
          style={{
            background: text.trim() ? 'var(--accent)' : 'var(--bg-elevated)',
            color: text.trim() ? 'var(--bg-base)' : 'var(--text-tertiary)',
          }}
        >
          Add
        </button>
        <button
          onClick={() => onDocumentsChange([...documents, ...SAMPLE_DOCS])}
          className="px-4 py-2 font-mono text-xs rounded-md transition-colors"
          style={{ background: 'var(--bg-elevated)', color: 'var(--text-secondary)', border: '1px solid var(--border-default)' }}
        >
          Load 20 Samples
        </button>
        {documents.length > 0 && (
          <button
            onClick={() => onDocumentsChange([])}
            className="ml-auto font-mono text-xs transition-colors"
            style={{ color: 'var(--danger)' }}
          >
            Clear
          </button>
        )}
      </div>

      {documents.length > 0 && (
        <div
          className="max-h-44 overflow-y-auto space-y-0.5 rounded-md p-2"
          style={{ background: 'var(--bg-elevated)', border: '1px solid var(--border-subtle)' }}
        >
          {documents.map((doc, i) => (
            <div
              key={i}
              className="flex items-start gap-2 text-xs py-1.5 px-2 rounded-sm group transition-colors"
              style={{ color: 'var(--text-secondary)' }}
            >
              <span className="font-mono shrink-0 w-5 text-right" style={{ color: 'var(--text-tertiary)', fontSize: '10px' }}>
                {i + 1}
              </span>
              <span className="truncate flex-1">{doc}</span>
              <button
                onClick={() => removeDoc(i)}
                className="opacity-0 group-hover:opacity-100 transition-opacity shrink-0 font-mono text-[10px]"
                style={{ color: 'var(--danger)' }}
              >
                x
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
