import { useMemo, useState } from 'react';
import type { Photo } from '../App';
import { distanceKm } from '../engine/area';
import type { Engine } from '../engine/client';
import { MODEL, TESTED, WORD_MODEL } from '../engine/models';
import { edgesOf } from '../engine/preprocess';
import type { ActiveBackend, AppliedClue, Framing, LabelResult, LoadProgress, ModelSize, RoiRect } from '../engine/types';
import { pct } from '../utils/record';
import { ClueBoard } from './ClueBoard';

interface Props {
  photo: Photo;
  bitmap: ImageBitmap;
  engine: Engine;
  progress: LoadProgress | null;
  backend: ActiveBackend;
  size: ModelSize;
  onSize: (s: ModelSize) => void;
  busy: boolean;
  names: Record<string, string>;
  framing: Framing;
  onFraming: (f: Framing) => void;
  onBox: (b: RoiRect) => void;
  mirrored: boolean;
  onMirror: () => void;
  only: string | null;
  onOnly: (code: string | null) => void;
  clues: AppliedClue[];
  onClues: (fn: (c: AppliedClue[]) => AppliedClue[]) => void;
  gpsShown: boolean;
  onGps: (v: boolean) => void;
  gpsKmFrom: { lat: number; lng: number };
}

const HINT: Record<Framing, string> = {
  middle: 'The model looks at the largest square in the middle of the photo, just as it did when it was tested.',
  wide: 'The model looks at three squares, from one side of the photo to the other, and uses their average. This suits panoramas.',
  box: 'Drag across the photo to draw a box, or pick one of the parts below. The model then looks only at that part.',
};

/** Everything a person can add to the photo: what to look at, what they already know, and the extras. */
export function Adjust(p: Props) {
  const { exif } = p.photo;
  const edges = useMemo(() => (p.framing === 'box' ? edgesOf(p.bitmap) : []), [p.framing, p.bitmap]);
  const [forgotten, setForgotten] = useState(false);
  const gps = exif?.gps;

  return (
    <aside className="res-side" aria-label="Add what you know">
      <h2 className="side-h">Add what you know</h2>

      <div className="fsec">
        <label className="fsec-h" htmlFor="only">The country, if you know it</label>
        <select id="only" value={p.only ?? ''} onChange={(e) => p.onOnly(e.target.value || null)}>
          <option value="">Any country</option>
          {Object.entries(p.names).sort((a, b) => a[1].localeCompare(b[1])).map(([code, name]) => <option key={code} value={code}>{name}</option>)}
        </select>
      </div>

      <details className="fsec">
        <summary className="fsec-h">A clue you can see</summary>
        <ClueBoard
          names={p.names}
          applied={p.clues}
          onAdd={(c) => p.onClues((l) => [...l, { ...c, active: true }])}
          onToggle={(id) => p.onClues((l) => l.map((c) => (c.id === id ? { ...c, active: !c.active } : c)))}
          onRemove={(id) => p.onClues((l) => l.filter((c) => c.id !== id))}
        />
      </details>

      <details className="fsec">
        <summary className="fsec-h">Look at one part of the photo</summary>
        <div className="seg full" role="group" aria-label="Part of the photo">
          {([['middle', 'The middle'], ['wide', 'Three parts'], ['box', 'A box']] as const).map(([f, label]) => (
            <button key={f} type="button" className={p.framing === f ? 'on' : ''} aria-pressed={p.framing === f} onClick={() => p.onFraming(f)}>{label}</button>
          ))}
        </div>
        <p className="hint" style={{ marginTop: 6 }}>{HINT[p.framing]}</p>
        {edges.length > 0 && (
          <div className="edges">
            {edges.map((e) => (
              <button key={e.label} type="button" title={e.label} aria-label={`Look at this part: ${e.label.toLowerCase()}`} onClick={() => p.onBox(e.box)}>
                <img src={e.picture} alt="" />
              </button>
            ))}
          </div>
        )}
        <label className="chk" style={{ marginTop: 8 }}>
          <input type="checkbox" checked={p.mirrored} onChange={p.onMirror} />
          Mirror the photo
        </label>
        <p className="hint">For reposts in which writing reads backwards.</p>
      </details>

      <details className="fsec">
        <summary className="fsec-h">Data in the file</summary>
        {exif ? (
          <dl className="kv">
            {(exif.make || exif.model) && (<><dt>Camera</dt><dd>{[exif.make, exif.model].filter(Boolean).join(' ')}</dd></>)}
            {exif.taken && (<><dt>Taken</dt><dd>{exif.taken}{exif.offset ? ` (UTC${exif.offset})` : ', by the camera’s clock'}</dd></>)}
            {exif.focalLength35mm && (<><dt>Lens</dt><dd>{Math.round(exif.focalLength35mm)} mm equivalent, about {Math.round(exif.hfovDeg ?? 0)}° wide</dd></>)}
            <dt>Position</dt>
            <dd>{!gps ? 'None' : p.gpsShown ? `${gps.lat.toFixed(5)}, ${gps.lng.toFixed(5)}` : 'There is one. Read the result first, then compare.'}</dd>
          </dl>
        ) : (
          <p className="hint">The file has no camera data. That is usual for pictures from the web or a messenger.</p>
        )}
        {gps && <button className="btn sm" type="button" style={{ marginTop: 8 }} onClick={() => p.onGps(!p.gpsShown)}>{p.gpsShown ? 'Hide the position' : 'Show the position'}</button>}
        {gps && p.gpsShown && (
          <p className="hint" style={{ marginTop: 6 }}>
            {Math.round(distanceKm(gps.lat, gps.lng, p.gpsKmFrom.lat, p.gpsKmFrom.lng)).toLocaleString('en')} km from place 1. A position in a file can be wrong or edited.
          </p>
        )}
      </details>

      <Words {...p} />

      <details className="fsec">
        <summary className="fsec-h">Model on this device</summary>
        <p className="hint">
          {p.backend === 'unknown' ? 'Not downloaded: what it made of the example’s photo is recorded.'
            : `Runs on ${p.backend === 'webgpu' ? 'the graphics card' : 'the processor, because this browser gives no access to the graphics card'}.`}
        </p>
        <label className="chk" style={{ marginTop: 8 }}>
          <input type="checkbox" checked={p.size === 'large'} disabled={p.busy} onChange={(e) => p.onSize(e.target.checked ? 'large' : 'small')} />
          Use the larger model
        </label>
        <p className="hint">
          It is a download of {MODEL.large.mb} MB instead of {MODEL.small.mb}. For half of the test photos its first place was less than {TESTED.large.median} km
          off, instead of {TESTED.small.median} km.
        </p>
        <button className="lnk" type="button" disabled={forgotten} onClick={() => void p.engine.forget().then(() => setForgotten(true))}>
          {forgotten ? 'Removed. The next visit downloads it again.' : 'Remove the downloaded model'}
        </button>
      </details>
    </aside>
  );
}

function Words({ engine, progress }: Props) {
  const [text, setText] = useState('');
  const [asPlaces, setAsPlaces] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState<LabelResult | null>(null);
  const lines = text.split('\n').map((l) => l.trim()).filter(Boolean).slice(0, 40);
  const run = async () => {
    setBusy(true);
    setError('');
    try {
      setResult(await engine.labels(lines, asPlaces));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };
  const p = progress?.stage === 'labels' ? progress : null;

  return (
    <details className="fsec">
      <summary className="fsec-h">Compare the photo with your own words</summary>
      <div className="stack">
        <p className="hint">Write places or descriptions, one on each line, and the model says which of them fits the photo best. The first time, this downloads another {WORD_MODEL.mb} MB. Nobody has tested how well it works, so please use it for ideas only.</p>
        <textarea rows={4} placeholder={'Lisbon\nPorto'} value={text} onChange={(e) => setText(e.target.value)} aria-label="Places or descriptions, one per line" />
        <label className="chk" style={{ alignSelf: 'auto' }}>
          <input type="checkbox" checked={asPlaces} onChange={(e) => setAsPlaces(e.target.checked)} />
          The lines are place names
        </label>
        <button className="btn sm" type="button" disabled={busy || lines.length < 2} onClick={() => void run()}>
          {busy ? (p?.totalBytes && !p.cached ? `${Math.round((p.loadedBytes / p.totalBytes) * 100)}% of ${Math.round(p.totalBytes / 1e6)} MB` : 'Comparing …') : 'Compare'}
        </button>
        {error && <p className="hint err">{error}</p>}
        {result?.items.map((i) => (
          <div key={i.label} className="bd-row">
            <span className="bd-lab"><span className="t">{i.label}</span></span>
            <span className="bd-track"><span className="bd-bar" style={{ width: `${Math.max(1, i.share * 70)}%` }} /><span className="bd-val">{pct(i.share)}</span></span>
          </div>
        ))}
      </div>
    </details>
  );
}
