import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Adjust } from './components/Adjust';
import { PhotoStage } from './components/PhotoStage';
import { Results } from './components/Results';
import { Start } from './components/Start';
import { Engine, type Weights } from './engine/client';
import { LEARN, partKey, printOf } from './engine/example';
import { readExif } from './engine/exif';
import type { Town } from './engine/locate';
import { mirror, partsOf } from './engine/preprocess';
import type { ActiveBackend, AppliedClue, ExifMetadata, Framing, Leads, LoadProgress, ModelSize, RoiRect } from './engine/types';
import { readWorld, type World } from './map/draw';
import type { RecordInput } from './utils/record';

export interface Photo {
  url: string;
  name: string;
  bitmap: ImageBitmap;
  mirrored: ImageBitmap | null;
  exif: ExifMetadata | null;
  /** Start of its SHA-256, only in the example. */
  print: string;
}

const MIDDLE: RoiRect = { x: 0.25, y: 0.25, w: 0.5, h: 0.5 };
const message = (e: unknown) => (e instanceof Error ? e.message : String(e));
const mb = (bytes: number) => `${Math.round(bytes / 1e6)}`;

const SIZE_KEY = 'autobolt.model';
function savedSize(): ModelSize {
  if (LEARN) return 'small'; // the example leaves people's own choice alone
  try {
    return localStorage.getItem(SIZE_KEY) === 'large' ? 'large' : 'small';
  } catch {
    return 'small'; // storage is off, for example in a private window
  }
}

const NO_MAP = 'The map could not be loaded. Reload the page.';

export function App() {
  const engine = useRef<Engine | null>(null);
  const [screen, setScreen] = useState<'photo' | 'result'>('photo');
  const [progress, setProgress] = useState<LoadProgress | null>(null);
  const [model, setModel] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle');
  const [backend, setBackend] = useState<ActiveBackend>('unknown');
  const [size, setSize] = useState(savedSize);
  const [names, setNames] = useState<Record<string, string>>({});
  const [world, setWorld] = useState<World | null>(null);
  const [towns, setTowns] = useState<Town[]>([]);
  const [error, setError] = useState<string | null>(null);

  const [photo, setPhoto] = useState<Photo | null>(null);
  const [isMirrored, setMirrored] = useState(false);
  const [framing, setFraming] = useState<Framing>('middle');
  const [box, setBox] = useState<RoiRect>(MIDDLE);
  const [only, setOnly] = useState<string | null>(null);
  const [clues, setClues] = useState<AppliedClue[]>([]);
  const [gpsShown, setGpsShown] = useState(false);
  const [leads, setLeads] = useState<Leads | null>(null);
  const [reading, setReading] = useState(false);
  const run = useRef(0); // only the newest reading of the photo may set the result

  useEffect(() => {
    const e = new Engine(setProgress);
    engine.current = e;
    fetch('data/world.json').then((r) => r.json()).then((t) => setWorld(readWorld(t))).catch(() => setError(NO_MAP));
    fetch('data/towns.json').then((r) => r.json()).then(setTowns).catch(() => {});
    return () => e.dispose();
  }, []);

  const loadModel = useCallback(async (wanted: ModelSize) => {
    setModel('loading');
    setSize(wanted);
    setError((e) => (e === NO_MAP ? e : null));
    try {
      const r = await engine.current!.load(wanted);
      setBackend(r.backend);
      setNames(r.names);
      setModel('ready');
      try {
        if (!LEARN) localStorage.setItem(SIZE_KEY, wanted);
      } catch {
        // the choice then lasts until the page is closed
      }
    } catch (e) {
      setModel('error');
      setSize('small'); // the one that "Try again" loads
      setError(message(e));
    }
  }, []);

  const weights = useMemo<Weights>(() => ({ only, clues: clues.filter((c) => c.active).map((c) => c.codes) }), [only, clues]);
  const latest = useRef(weights);
  latest.current = weights;
  const bitmap = photo ? (isMirrored && photo.mirrored) || photo.bitmap : null;

  const show = (e: unknown) =>
    setError(message(e) === 'nothing-left' ? 'No area is left with this country and these clues. Take one of them out.' : message(e));

  // Read the photo as soon as it and the model are there, and again when another part of it is chosen.
  useEffect(() => {
    if (model !== 'ready' || !bitmap) return;
    const id = ++run.current;
    setReading(true);
    setError(null);
    const timer = setTimeout(async () => {
      try {
        let used = latest.current;
        const r = await engine.current!.analyze(partsOf(bitmap, framing, box), used, partKey(photo!.print, framing, box, isMirrored));
        let now: Leads = r;
        // a country or clue may have been set while the photo was being read
        while (id === run.current && used !== latest.current) now = await engine.current!.again((used = latest.current));
        if (id !== run.current) return;
        setBackend(r.backend);
        setLeads(now);
      } catch (e) {
        if (id === run.current) show(e);
      } finally {
        if (id === run.current) setReading(false);
      }
    }, 30);
    return () => clearTimeout(timer);
  }, [model, bitmap, framing, framing === 'box' ? box : null]); // eslint-disable-line react-hooks/exhaustive-deps

  // A country or a clue only changes the weights; the photo need not be read again.
  useEffect(() => {
    if (!leads || reading) return;
    const id = run.current;
    setError(null);
    engine.current!.again(weights).then((r) => id === run.current && setLeads(r)).catch(show);
  }, [weights]); // eslint-disable-line react-hooks/exhaustive-deps

  const open = useCallback(
    async (file: Blob, name: string) => {
      let bmp: ImageBitmap;
      try {
        bmp = await createImageBitmap(file);
      } catch {
        setError(`${name} could not be read as a picture. Try a JPEG, PNG or WebP file.`);
        return;
      }
      const exif = await readExif(file);
      const print = LEARN ? await printOf(file) : '';
      run.current++;
      setPhoto((old) => {
        if (old) URL.revokeObjectURL(old.url);
        old?.bitmap.close();
        old?.mirrored?.close();
        return { url: URL.createObjectURL(file), name, bitmap: bmp, mirrored: null, exif, print };
      });
      setMirrored(false);
      setFraming('middle');
      setBox(MIDDLE);
      setOnly(null);
      setClues([]);
      setGpsShown(false);
      setLeads(null);
      setError(null);
      setScreen('result');
      if (model === 'idle' || model === 'error') void loadModel(size);
    },
    [model, loadModel, size],
  );

  useEffect(() => {
    const paste = (e: ClipboardEvent) => {
      const f = [...(e.clipboardData?.items ?? [])].find((i) => i.type.startsWith('image/'))?.getAsFile();
      if (f) void open(f, f.name || 'Pasted picture');
    };
    window.addEventListener('paste', paste);
    return () => window.removeEventListener('paste', paste);
  }, [open]);

  const flip = async () => {
    if (!photo) return;
    if (!photo.mirrored) {
      const m = await mirror(photo.bitmap);
      setPhoto((p) => p && { ...p, mirrored: m });
    }
    setMirrored((v) => !v);
  };

  const notes: string[] = [];
  if (photo) {
    const { width: w, height: h } = photo.bitmap;
    if (Math.min(w, h) < 256) notes.push(`The photo is small (${w} × ${h} pixels), so the model sees little detail.`);
    if (Math.max(w, h) / Math.min(w, h) > 1.7 && framing === 'middle') notes.push('This photo is long, and the model only sees the square in its middle. If something telling lies outside it, try "Look at one part of the photo".');
  }

  const download = progress?.stage === 'model' && !progress.cached && progress.totalBytes > 0 ? progress : null;
  const status =
    model === 'error' ? null
    : download && (model !== 'ready' || reading) ? `Downloading the model, ${mb(download.loadedBytes)} of ${mb(download.totalBytes)} MB. This happens once; the browser keeps a copy.`
    : model !== 'ready' ? `${progress?.message ?? 'Starting'} …`
      : reading ? `Reading the photo …${backend === 'wasm' ? ' This browser has no access to the graphics card, so it can take up to a minute.' : ''}`
      : null;

  const record: RecordInput | null = photo && leads && {
    leads,
    name: photo.name,
    size: { w: photo.bitmap.width, h: photo.bitmap.height },
    framing,
    box,
    mirrored: isMirrored,
    onlyName: only && (names[only] ?? only),
    clues,
    gps: gpsShown ? photo.exif?.gps ?? null : null,
  };

  return (
    <div className="app">
      <header className="bar">
        <button className="brand" type="button" title="Back to the first screen" onClick={() => setScreen('photo')}>
          <svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true">
            <circle cx="10" cy="10" r="6.5" fill="none" stroke="currentColor" strokeWidth="1.6" />
            <path d="M10 1v5M10 14v5M1 10h5M14 10h5" stroke="currentColor" strokeWidth="1.6" />
            <circle cx="10" cy="10" r="1.8" fill="currentColor" />
          </svg>
          <b>Investigations Lab</b>
          <span>AutoBolt</span>
        </button>
        <div className="seg" role="group" aria-label="Steps">
          {(['photo', 'result'] as const).map((s) => (
            <button key={s} type="button" className={screen === s ? 'on' : ''} aria-current={screen === s ? 'step' : undefined} disabled={s === 'result' && !photo} onClick={() => setScreen(s)}>
              {s === 'photo' ? 'Photo' : 'Result'}
            </button>
          ))}
        </div>
      </header>

      {screen === 'photo' && <Start onOpen={open} error={error} />}

      {screen === 'result' && photo && (
        <main className="screen res">
          <section className="res-photo" aria-label="Photo">
            <PhotoStage url={photo.url} name={photo.name} mirrored={isMirrored} drawing={framing === 'box'} roi={box} onRoiDone={setBox} />
            <p className="stage-meta">
              <span className="t" title={photo.name}>{photo.name}</span>
              <button className="lnk" type="button" onClick={() => setScreen('photo')}>Use another photo</button>
            </p>
            {notes.map((n) => <p key={n} className="hint">{n}</p>)}
          </section>

          <div className="res-main">
            <div role="status" aria-live="polite">
              {status && (
                <div className={`wait${leads ? ' small' : ''}`}>
                  <p>{status}</p>
                  <progress className="progress" {...(download ? { max: download.totalBytes, value: download.loadedBytes } : {})} aria-label="Progress" />
                </div>
              )}
            </div>
            {error && (
              <p className="note err" role="alert">
                {model === 'error' ? `The model could not be loaded. ${error}. ` : error}
                {model === 'error' && <button type="button" className="btn sm" onClick={() => void loadModel(size)}>Try again</button>}
              </p>
            )}
            {record && world && <Results record={record} world={world} towns={towns} photo={bitmap!} stale={reading} />}
          </div>

          {leads && (
            <Adjust
              photo={photo}
              bitmap={bitmap!}
              engine={engine.current!}
              progress={progress}
              backend={backend}
              size={size}
              onSize={(s) => void loadModel(s)}
              busy={model === 'loading' || reading}
              names={names}
              framing={framing}
              onFraming={setFraming}
              onBox={setBox}
              mirrored={isMirrored}
              onMirror={() => void flip()}
              only={only}
              onOnly={setOnly}
              clues={clues}
              onClues={setClues}
              gpsShown={gpsShown}
              onGps={setGpsShown}
              gpsKmFrom={leads.places[0]}
            />
          )}
        </main>
      )}
    </div>
  );
}
