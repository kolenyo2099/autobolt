import { useState } from 'react';
import { searchAllClues } from '../engine/clues';
import type { AnalysisResult, ClueMatch, EvidenceEntry } from '../engine/types';

interface ClueBoardProps {
  result: AnalysisResult | null;
  entries: EvidenceEntry[];
  onAdd: (entry: EvidenceEntry) => void;
  onToggle: (id: string) => void;
  onRemove: (id: string) => void;
}

const PRESETS = [
  { label: 'Traffic drives on the left', q: 'left' },
  { label: 'Traffic drives on the right', q: 'right' },
  { label: 'Phone code +81', q: '+81' },
  { label: 'Plate prefix 06', q: '06' },
];

/** Look up a clue you can see in the photo (driving side, phone code, plate or area code, territory). */
export function ClueBoard({ result, entries, onAdd, onToggle, onRemove }: ClueBoardProps) {
  const [query, setQuery] = useState('');
  const [busy, setBusy] = useState(false);
  const [matches, setMatches] = useState<ClueMatch[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const run = async (q: string) => {
    q = q.trim();
    if (!q || !result) return;
    setBusy(true);
    setError(null);
    try {
      setMatches(await searchAllClues(q, result.countries, result.countries[0]?.code));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="stack">
      <p className="hint">
        Type something you can see in the photo, such as a phone code, a plate prefix or the side of the road traffic
        drives on. A clue you apply re-weights the country list; it does not move the map leads.
      </p>
      <div className="ctl">
        {PRESETS.map((p) => (
          <button key={p.q} type="button" className="pchip" onClick={() => { setQuery(p.q); void run(p.q); }}>
            {p.label}
          </button>
        ))}
      </div>
      <form className="ctl" onSubmit={(e) => { e.preventDefault(); void run(query); }}>
        <input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="+81, left, WP, 京A"
          aria-label="Clue to look up"
          style={{ flex: 1 }}
        />
        <button type="submit" className="btn sm" disabled={!result || !query.trim() || busy}>
          {busy ? 'Looking up' : 'Look up'}
        </button>
      </form>
      {error && <p className="hint err">{error}</p>}
      {matches && matches.length === 0 && <p className="hint">Nothing in the offline tables matches that.</p>}
      {matches?.map((m) => (
        <div key={m.id} className="match">
          <div>
            <div>{m.title}</div>
            <div className="s">{m.subtitle}</div>
          </div>
          <button
            type="button"
            className="btn sm"
            disabled={m.countryCodes.length === 0}
            title={m.countryCodes.length ? `Favours ${m.countryCodes.slice(0, 6).join(', ')}` : 'No country in the list matches'}
            onClick={() =>
              onAdd({
                id: `${m.id}-${Date.now()}`,
                kind: m.kind,
                label: m.title,
                detail: m.subtitle,
                status: m.status,
                countryCodes: m.countryCodes,
                likelihoodRatio: m.likelihoodRatio,
                active: true,
                source: 'lookup',
              })
            }
          >
            Apply
          </button>
        </div>
      ))}
      {entries.length > 0 && (
        <div>
          <p className="side-t">Applied clues</p>
          {entries.map((ev) => (
            <div key={ev.id} className="ev">
              <label>
                <input type="checkbox" checked={ev.active} onChange={() => onToggle(ev.id)} />
                <span>{ev.label}</span>
              </label>
              <button type="button" className="btn sm ghost" aria-label={`Remove ${ev.label}`} onClick={() => onRemove(ev.id)}>
                Remove
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
