import { useState } from 'react';
import { searchClues } from '../engine/clues';
import type { AppliedClue, Clue } from '../engine/types';

const EXAMPLES = [
  ['Traffic on the left', 'left'],
  ['Traffic on the right', 'right'],
  ['Phone code +81', '+81'],
  ['Plate 06', '06'],
];

interface Props {
  names: Record<string, string>;
  applied: AppliedClue[];
  onAdd: (clue: Clue) => void;
  onToggle: (id: string) => void;
  onRemove: (id: string) => void;
}

/** Looks up something seen in the photo and lowers the weight of the countries it does not fit. */
export function ClueBoard({ names, applied, onAdd, onToggle, onRemove }: Props) {
  const [query, setQuery] = useState('');
  const [found, setFound] = useState<Clue[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const run = async (q: string) => {
    setQuery(q);
    setError(null);
    try {
      setFound(await searchClues(q, names));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <div className="stack">
      <p className="hint">The side of the road, a phone code, a number plate or a place name. Countries that do not fit the clue then count one tenth.</p>
      <div className="ctl chips">
        {EXAMPLES.map(([label, q]) => (
          <button key={q} type="button" className="pchip" onClick={() => void run(q)}>{label}</button>
        ))}
      </div>
      <form className="ctl" onSubmit={(e) => { e.preventDefault(); void run(query); }}>
        <input type="search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="+81, left, 京A" aria-label="Clue to look up" style={{ flex: 1 }} />
        <button type="submit" className="btn sm" disabled={!query.trim()}>Look up</button>
      </form>
      {error && <p className="hint err">{error}</p>}
      {found?.length === 0 && <p className="hint">The tables have nothing for that. They cover calling codes and driving sides of all countries, and number plates of eight.</p>}
      {found?.map((c) => {
        const on = applied.some((a) => a.id === c.id);
        return (
          <div key={c.id} className="match">
            <div>
              <div>{c.title}</div>
              <div className="s">{c.detail}</div>
            </div>
            <button type="button" className="btn sm" disabled={on || !c.codes.length} title={c.codes.length ? undefined : 'AutoBolt knows no photos from there'} onClick={() => onAdd(c)}>
              {on ? 'Used' : 'Use'}
            </button>
          </div>
        );
      })}
      {applied.length > 0 && (
        <div>
          <p className="side-t">Clues in use</p>
          {applied.map((c) => (
            <div key={c.id} className="ev">
              <label>
                <input type="checkbox" checked={c.active} onChange={() => onToggle(c.id)} />
                <span>{c.title}</span>
              </label>
              <button type="button" className="btn sm ghost" aria-label={`Remove ${c.title}`} onClick={() => onRemove(c.id)}>Remove</button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
